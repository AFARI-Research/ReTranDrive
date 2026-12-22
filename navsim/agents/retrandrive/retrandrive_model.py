from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from navsim.agents.retrandrive.utils import forward_timing, pylogger
from navsim.agents.retrandrive.utils.utils import grpo_setting

from .decoders.decoder_score.score import ScoreDecoder
from .decoders.decoder_traj import TrajectoryDecoder
from .encoders.image.dinov2_lora import ImgEncoder


log = pylogger.get_pylogger(__name__)


CAMERA_CONFIG_KEYS: Tuple[str, ...] = (
    "cam_f0",
    "cam_l0",
    "cam_l1",
    "cam_l2",
    "cam_r0",
    "cam_r1",
    "cam_r2",
    "cam_b0",
)


class RetrandriveModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self._config = config
        self.poses_num = config.num_poses
        self.state_size = 3
        self.embed_dims = self._config.tf_d_model
        self.b2d = bool(getattr(config, "b2d", False))

        self.num_cams = self._count_enabled_sensors(CAMERA_CONFIG_KEYS)
        self.num_lidar = 1 if len(self._config["lidar_pc"]) > 0 else 0

        self._build_scene_backbones(config)
        if self._config.full_history_status:
            self.hist_encoding = nn.Linear(11 * 4, config.tf_d_model)
        else:
            self.hist_encoding = nn.Linear(11, config.tf_d_model)

        self.trajectory_decoder = TrajectoryDecoder(config)
        self._use_diffusion_decoder = bool(getattr(config, "use_diffusion_decoder", False))
        self._shape_logged = False
        self._train_scorer = bool(getattr(config, "train_scorer", True))
        self.score_decoder = ScoreDecoder(config)
        self._rl_residual_only = bool(getattr(config, "rl_enabled", False)) and bool(
            getattr(config, "rl_residual_only", True)
        )
        self._rwr_enabled = bool(getattr(config, "rwr_enabled", False))
        grpo_cfg = getattr(config, "grpo", None) or {}
        self._grpo_enabled = bool(grpo_setting(grpo_cfg, "enabled", False))
        self._grpo_bc_coef = float(grpo_setting(grpo_cfg, "bc_coef", 0.0))
        # Where the transition reward's reference trajectory comes from. "stage2" reads the frozen
        # Stage-2 deployment out of the EC reference cache; "policy" rolls the live policy out on the
        # previous observation frame, which is the credit-assignment ablation's ID 2/3. See
        # `_attach_grpo_reference`.
        self._ec_policy_reference = (
            str(grpo_setting(grpo_cfg, "reward_ec_reference", "stage2")).lower() == "policy"
        )
        # Whether that reference also receives the transition advantage (ID 3's bilateral penalty).
        self._ec_ref_gradient = bool(grpo_setting(grpo_cfg, "reward_ec_ref_gradient", False))

        self._configure_trainable_parameters()
        # Lightning >= 2.2 deliberately no longer calls LightningModule.train() at the start
        # of fit (Lightning #18951, "preserves the user's configuration of frozen layers"),
        # so whatever mode a module is built in is the mode it trains in. nn.Module defaults
        # to training=True, which means the frozen part has to be put into eval mode here or
        # never. See train() for why it must be in eval mode at all.
        if self._rl_residual_only or self._rwr_enabled or self._grpo_enabled:
            self.train(True)

    def _count_enabled_sensors(self, keys: Tuple[str, ...]) -> int:
        return sum(1 for key in keys if len(self._config[key]) > 0)

    def _build_scene_backbones(self, config) -> None:
        if self.num_cams > 0:
            config_image_backbone = config["image_backbone"]
            config_image_backbone["image_size"] = config["image_size"]
            config_image_backbone["num_scene_tokens"] = config["num_scene_tokens"]
            config_image_backbone["tf_d_model"] = config["tf_d_model"]
            self.image_backbone = ImgEncoder(config_image_backbone)
            self.scene_embeds = nn.Parameter(
                torch.randn(
                    1,
                    self.num_cams,
                    self._config.num_scene_tokens,
                    self.image_backbone.num_features,
                )
                * 1e-6,
                requires_grad=True,
            )

        if self.num_lidar > 0:
            config_lidar_backbone = config["lidar_backbone"]
            config_lidar_backbone["image_size"] = config["lidar_image_size"]
            config_lidar_backbone["num_scene_tokens"] = config["num_scene_tokens"]
            config_lidar_backbone["tf_d_model"] = config["tf_d_model"]
            self.lidar_backbone = ImgEncoder(config_lidar_backbone)
            lidar_num_features = getattr(
                self,
                "image_backbone",
                self.lidar_backbone,
            ).num_features
            self.lidar_scene_embeds = nn.Parameter(
                torch.randn(
                    1,
                    self.num_lidar,
                    self._config.num_scene_tokens,
                    lidar_num_features,
                )
                * 1e-6,
                requires_grad=True,
            )

    def _configure_trainable_parameters(self) -> None:
        if self._rl_residual_only:
            for p in self.parameters():
                p.requires_grad = False
            for p in self.score_decoder.rl_residual_head.parameters():
                p.requires_grad = True
            log.info(
                "rl_residual_only=True: %s of %s parameters trainable.",
                sum(p.numel() for p in self.parameters() if p.requires_grad),
                sum(p.numel() for p in self.parameters()),
            )
            return

        train_diffusion_decoder_only = bool(
            getattr(self._config, "train_diffusion_decoder_only", False)
        )
        if not train_diffusion_decoder_only:
            self._set_score_decoder_trainable(self._train_scorer)
            return

        if not self._use_diffusion_decoder:
            log.warning(
                "train_diffusion_decoder_only=True but diffusion decoder is disabled; skip freeze."
            )
            self._set_score_decoder_trainable(self._train_scorer)
            return

        for p in self.parameters():
            p.requires_grad = False

        diffusion_decoder = self.trajectory_decoder.diffusion_decoder
        if diffusion_decoder is not None:
            for p in diffusion_decoder.parameters():
                p.requires_grad = True

        if self._train_scorer:
            self._set_score_decoder_trainable(True)

    def _set_score_decoder_trainable(self, trainable: bool) -> None:
        for p in self.score_decoder.parameters():
            p.requires_grad = trainable

    def train(self, mode: bool = True):
        """
        RL fits one head on top of a frozen model, so the frozen part stays in eval mode
        even inside training_step. Two reasons, both about the scorer having to rank the
        same proposals it will be given at deployment: the scorer's own dropout would
        perturb the base logit the correction is measured against, and the diffusion
        decoder's train branch reconstructs a ground-truth-noised sample in one step
        instead of running the 12-step DDIM sampler eval uses.

        Reward-weighted regression has the same requirement one level up: the reward is
        computed on samples drawn by the deployment sampler, so the AR anchors those samples
        are conditioned on must be the deployment anchors. With dropout live in the AR path
        they move by up to 0.05 m, and the objective would then improve a distribution that
        never occurs at deployment.

        Note this is not what puts the model in eval mode during fit -- Lightning never
        calls it there. __init__ does. This only keeps the invariant if someone calls
        train() explicitly.
        """
        if self._rl_residual_only:
            super().train(False)
            self.score_decoder.rl_residual_head.train(mode)
            return self

        if self._rwr_enabled or self._grpo_enabled:
            super().train(False)
            # Delegates: the trajectory decoder keeps its AR anchors in eval mode and lets only
            # the diffusion decoder follow `mode`.
            self.trajectory_decoder.train(mode)
            # Flag only, no recursion: the scene encoder and scorer stay in eval mode, but
            # forward() reads `self.training` to decide whether to run the frozen scorer under
            # no_grad, which is what makes `train/score` -- the deployed metric -- observable.
            self.training = mode
            return self

        return super().train(mode)

    def scene_encoder(
        self,
        features: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        ego_status_last = features["ego_status"][:, -1]
        if self._config.full_history_status:
            ego_status = features["ego_status"].flatten(-2)
        else:
            ego_status = ego_status_last
        log.debug(f"Ego Status - {ego_status.shape}")

        ego_token = self.hist_encoding(ego_status)[:, None]
        log.debug(f"Ego features - {ego_token.shape}")

        batch_size = ego_status.shape[0]
        scene_features: List[torch.Tensor] = []

        if self.num_cams > 0:
            if "image" in features:
                img = features["image"]
            elif "camera_feature" in features:
                img = features["camera_feature"]
            else:
                raise ValueError("Expected image or camera_feature in features.")

            scene_tokens = self.scene_embeds.repeat(batch_size, 1, 1, 1)
            image_scene_tokens = self.image_backbone(img, scene_tokens)
            forward_timing.mark("backbone")
            if forward_timing.ENABLED and not self._shape_logged:
                self._shape_logged = True
                patch = self.image_backbone.patch_size
                log.info(
                    "FORWARD_SHAPE images=%s patches/image=%s kept/image=%s -> %s",
                    img.shape[0] * img.shape[1],
                    (img.shape[-2] // patch) * (img.shape[-1] // patch),
                    self._config.num_scene_tokens,
                    tuple(image_scene_tokens.shape),
                )
            log.debug(f"Backbone image - {image_scene_tokens.shape}")
            scene_features.append(image_scene_tokens)

        if self.num_lidar > 0:
            img = features["lidar_feature"]
            scene_tokens = self.lidar_scene_embeds.repeat(batch_size, 1, 1, 1)
            lidar_scene_tokens = self.lidar_backbone(img, scene_tokens)
            log.debug(f"Backbone lidar - {lidar_scene_tokens.shape}")
            scene_features.append(lidar_scene_tokens)

        encoded_scene = torch.cat(scene_features, dim=1)

        return {
            "ego_status_last": ego_status_last,
            "ego_status": ego_status,
            "ego_token": ego_token,
            "scene_features": encoded_scene,
        }


    def _attach_grpo_selection(
        self,
        output: Dict[str, torch.Tensor],
        encoded_features: Dict[str, torch.Tensor],
        features: Dict[str, torch.Tensor],
    ) -> None:
        """
        Reduce the K-draw rollout to one trajectory per draw, then take its log-prob with gradient.

        The frozen scorer is re-run on every draw's own 64 proposals rather than once on draw 0.
        That is not a cost we can avoid: the mode the scorer deploys changes between draws 74% of
        the time (measured mode stability 0.265 at K=8), so selecting once on draw 0 would score a
        trajectory no other draw actually deploys, and the reward would not be the deployed metric.

        Writes into ``output``:
          ``grpo_selected_trajectory``  ``[batch, K, poses, 3]`` -- what the loss must simulate
          ``grpo_logprobs``             ``[batch, steps, K]`` with gradient -- the only grad path
          ``grpo_bc_logprobs``          ``[batch, steps, bc_modes]`` with gradient, if bc_coef > 0
        """
        group_proposals = output.get("grpo_group_proposals")
        chain = output.get("grpo_chain")
        if group_proposals is None or chain is None:
            return
        batch_size, group_size, num_modes = group_proposals.shape[:3]
        num_poses = group_proposals.shape[3]

        with torch.no_grad():
            group_logits = torch.stack(
                [
                    self.score_decoder(
                        proposals=group_proposals[:, group_idx],
                        scene_features=encoded_features["scene_features"],
                        ego_token=encoded_features["ego_token"],
                        vlm_hidden_state=features.get("vlm_hidden_state"),
                    )["pdm_score"]
                    for group_idx in range(group_size)
                ],
                dim=1,
            )
        # This is the same autocast-cache hazard `grpo_reference_rollout` documents: the scorer is
        # scored here under no_grad and run again with gradient at the end of the forward. Today
        # `grpo_bc_logprobs` clears the cache on its way out and that happens to land in between;
        # with `grpo.bc_coef=0` nothing would, and the closing scorer call would lose the gradient
        # to every cached weight. The clear belongs to the no_grad pass, not to a later neighbour.
        torch.clear_autocast_cache()
        selected = torch.argmax(group_logits, dim=2)  # [batch, K]
        output["grpo_group_logits"] = group_logits
        output["grpo_selected_idx"] = selected

        batch_idx = torch.arange(batch_size, device=selected.device)[:, None]
        group_idx = torch.arange(group_size, device=selected.device)[None, :]
        output["grpo_selected_trajectory"] = group_proposals[batch_idx, group_idx, selected]

        # chain is [batch, steps + 1, K, modes, poses, 3]; keep the one selected mode per draw.
        chain_len = chain.shape[1]
        mode_index = selected[:, None, :, None, None, None].expand(
            batch_size, chain_len, group_size, 1, num_poses, 3
        )
        selected_chain = chain.gather(3, mode_index).squeeze(3)
        # The anchors are per-mode and shared across draws, so the same gather on the mode axis.
        anchors = output["grpo_anchors"]
        selected_anchors = anchors[batch_idx, selected]

        output["grpo_logprobs"] = self.trajectory_decoder.grpo_logprobs(
            selected_chain,
            output["grpo_timesteps"],
            selected_anchors,
            features.get("vlm_hidden_state"),
            encoded_features["ego_status_last"][..., 3:],
        )
        if self._grpo_bc_coef > 0.0:
            output["grpo_bc_logprobs"] = self.trajectory_decoder.grpo_bc_logprobs(
                anchors,
                features.get("vlm_hidden_state"),
                encoded_features["ego_status_last"][..., 3:],
                features.get("scenario_token"),
            )
        # Consumed here. Dropping them keeps the rollout's 64-mode tensors from being held alive
        # through the loss and the simulator call, which is the longest-lived part of the step.
        output.pop("grpo_chain")
        output.pop("grpo_anchors")
        output.pop("grpo_timesteps")

    def _attach_grpo_reference(
        self,
        output: Dict[str, torch.Tensor],
        features: Dict[str, torch.Tensor],
    ) -> None:
        """Roll the live policy out on the previous observation frame and keep its deployment.

        This is the on-policy arm of the transition reward. The EC term compares the trajectory a
        draw deploys now against a trajectory deployed 0.5 s earlier, and what that reference *is*
        is the whole question: under ``stage2`` it is a frozen checkpoint's deployment read from a
        cache, and here it is the live policy's own. The consequence is that a draw is scored
        against the distribution it is actually being pulled away from -- which is what makes the
        term a preference between two of the policy's own outputs rather than a fixed target.

        The reference's inputs ride on the same sample. ``ref_image``/``ref_ego_status`` are the
        frame before the current one, its VLM hidden state comes from the existing feature cache
        under the previous frame's token, and the AR anchors come off the same frozen head the
        deployed frame uses. Nothing is cached across steps, so the reference follows the policy
        as it moves -- that is the point, and it is why this cannot be precomputed offline.

        The trajectory is left in the reference frame (its own origin, heading 0). That is not a
        shortcut: EC is built from acceleration, jerk, yaw rate and yaw acceleration, all of which
        a rigid transform leaves alone, so where the reference frame sits in the world cannot change
        the number. The agent relabels it onto the current ego pose before simulating it, which is
        the same rigid move.
        """
        if "ref_image" not in features or "ref_ego_status" not in features:
            raise ValueError(
                "grpo.reward_ec_reference=policy needs ref_image/ref_ego_status in the batch "
                "features; RetrandriveFeatureBuilder emits them when the same key is set."
            )
        # Both frames' VLM contexts come from the same cache, keyed by their own token. Everywhere
        # `vlm_hidden_state` is read it is optional, so a reference frame whose entry is missing does
        # not raise -- it silently conditions the reference on nothing while the deployed frame keeps
        # its context, and the pair ID 2/3 compares stops being a comparison of like with like. The
        # dataset resolves the previous token, so an absent key here means the pairing failed, not
        # that this arm runs without VLM features.
        if "vlm_hidden_state" in features and features.get("ref_vlm_hidden_state") is None:
            raise ValueError(
                "grpo.reward_ec_reference=policy: the batch carries the deployed frame's "
                "vlm_hidden_state but no ref_vlm_hidden_state for the previous frame. The dataset "
                "resolves it from `self._previous_tokens`; a token with no entry there has no "
                "reference frame to be conditioned on."
            )
        ref_features = {
            "ego_status": features["ref_ego_status"][:, None],
            "image": features["ref_image"],
        }
        if "ref_lidar_feature" in features:
            ref_features["lidar_feature"] = features["ref_lidar_feature"]
        ref_encoded = self.scene_encoder(ref_features)
        output.update(
            grpo_reference_rollout(
                self.trajectory_decoder,
                self.score_decoder,
                ref_encoded,
                features.get("ref_vlm_hidden_state"),
                with_logprobs=self._ec_ref_gradient,
            )
        )
        # Carried to the scorer rather than kept here: the reference is simulated next to the
        # current frame's states, and that is where its initial velocity has to come from.
        output["grpo_ref_ego_status"] = features["ref_ego_status"]
        forward_timing.mark("grpo_reference")

    def forward(
        self,
        features: Dict[str, torch.Tensor],
        targets: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        forward_timing.mark("start")

        encoded_features = self.scene_encoder(features)
        forward_timing.mark("encoder_rest")
        output = self.trajectory_decoder(
            ego_token=encoded_features["ego_token"],
            scene_features=encoded_features["scene_features"],
            ego_status_last=encoded_features["ego_status_last"],
            vlm_hidden_state=features.get("vlm_hidden_state"),
            scenario_token=features.get("scenario_token"),
            targets=targets,
        )
        forward_timing.mark("traj_decoder")

        if self.training and self._grpo_enabled:
            self._attach_grpo_selection(output, encoded_features, features)
            forward_timing.mark("grpo_select")
            if self._ec_policy_reference:
                self._attach_grpo_reference(output, features)

        if self.training and not self._train_scorer:
            forward_timing.report()
            proposals = output["proposals"]
            # The scorer is frozen, but reward-weighted regression still needs its choice: the
            # deployed metric is the score of the *selected* proposal, so a run that lifts the
            # pool while the frozen scorer starts picking worse would otherwise be invisible
            # until navtest. Run it without gradient rather than reporting zeros.
            if self._rwr_enabled:
                with torch.no_grad():
                    score_output = self.score_decoder(
                        proposals=proposals,
                        scene_features=encoded_features["scene_features"],
                        ego_token=encoded_features["ego_token"],
                        vlm_hidden_state=features.get("vlm_hidden_state"),
                    )
                output.update(score_output)
                pdm_score = score_output["pdm_score"]
                output["trajectory"] = proposals[
                    torch.arange(pdm_score.shape[0], device=pdm_score.device),
                    torch.argmax(pdm_score, dim=1),
                ]
                return output
            output["trajectory"] = proposals[:, 0]
            output["pdm_score"] = torch.zeros(
                proposals.shape[0],
                proposals.shape[1],
                device=proposals.device,
                dtype=proposals.dtype,
            )
            output["pred_logit"] = None
            output["pred_logit2"] = None
            output["pred_agents_states"] = None
            output["pred_area_logit"] = None
            output["bev_semantic_map"] = None
            output["agent_states"] = None
            output["agent_labels"] = None
            return output

        score_output = self.score_decoder(
            proposals=output["proposals"],
            scene_features=encoded_features["scene_features"],
            ego_token=encoded_features["ego_token"],
            vlm_hidden_state=features.get("vlm_hidden_state"),
        )
        output.update(score_output)
        forward_timing.mark("score_decoder")
        forward_timing.report()

        pdm_score = score_output["pdm_score"]
        selected_idx = torch.argmax(pdm_score, dim=1)
        output["trajectory"] = output["proposals"][
            torch.arange(pdm_score.shape[0], device=pdm_score.device),
            selected_idx,
        ]
        output["selected_idx"] = selected_idx

        # The K-draw diagnostic measures how much the deployed mode gains from a better draw. That
        # mode is chosen by the scorer, so choosing it once on group 0 conditions the comparison on
        # "group 0's draw already looked best" and understates the gain. Score every group's own
        # proposals so the diagnostic can pick each group's mode independently.
        noise_group_proposals = output.get("noise_group_proposals")
        if noise_group_proposals is not None:
            group_logits = [pdm_score]
            with torch.no_grad():
                for group_idx in range(1, noise_group_proposals.shape[1]):
                    group_logits.append(
                        self.score_decoder(
                            proposals=noise_group_proposals[:, group_idx],
                            scene_features=encoded_features["scene_features"],
                            ego_token=encoded_features["ego_token"],
                            vlm_hidden_state=features.get("vlm_hidden_state"),
                        )["pdm_score"]
                    )
            output["noise_group_logits"] = torch.stack(group_logits, dim=1)

        return output


def grpo_reference_rollout(
    trajectory_decoder: TrajectoryDecoder,
    score_decoder: ScoreDecoder,
    ref_encoded: Dict[str, torch.Tensor],
    ref_vlm_hidden_state: Optional[torch.Tensor],
    with_logprobs: bool,
) -> Dict[str, torch.Tensor]:
    """
    One on-policy draw at the reference frame, reduced to the mode the frozen scorer deploys.

    Same three steps as ``_attach_grpo_selection``, at K=1: the frozen AR head proposes, the sampler
    draws, the scorer picks. K=1 because the reference is one trajectory -- the one the policy
    deployed -- not a group an advantage has to be centred over. The draw is stochastic for the same
    reason the group's are: ``reward_ec_ref_gradient`` needs a density to write on the reference,
    and at eta=0 the chain is a Dirac delta with none.

    ``grpo_ref_trajectory`` is detached. The transition reward reaches the policy through
    ``grpo_ref_logprobs``, never through the sampled trajectory, exactly as the group's does. That
    split is the ablation's second axis: with ``reward_ec_ref_gradient`` the log-prob is asked for
    and enters the loss, without it every gradient in the batch still points at the current draw
    only.
    """
    anchors, _ = trajectory_decoder.ar_anchors(
        ref_encoded["ego_token"], ref_encoded["scene_features"], ref_encoded["ego_status_last"]
    )
    ego_status_feature = ref_encoded["ego_status_last"][..., 3:]
    rollout = trajectory_decoder.grpo_rollout(
        anchors, ref_vlm_hidden_state, ego_status_feature, None, group_size=1
    )
    proposals = rollout["grpo_group_proposals"][:, 0]
    chain = rollout["grpo_chain"][:, :, 0]
    with torch.no_grad():
        logits = score_decoder(
            proposals=proposals,
            scene_features=ref_encoded["scene_features"],
            ego_token=ref_encoded["ego_token"],
            vlm_hidden_state=ref_vlm_hidden_state,
        )["pdm_score"]
    # The deployed frame's scorer runs again, with gradient, at the end of this same forward, and
    # under 16-mixed the whole step is one autocast region (`Precision.train_step_context`), so the
    # fp16 weight copies the pass above deposits are the ones that pass gets handed. A copy made
    # under no_grad carries no autograd edge, and the parameter behind it then comes out of the
    # backward with grad=None: measured 48 of the score decoder's 68 parameters, while the output
    # still required grad through the layers whose weights were not cached -- so nothing raises
    # until DDP reports the parameters as unused at the next step. Same hazard, same fix as
    # `rollout_chains` and `grpo_bc_logprobs` in the DiT.
    torch.clear_autocast_cache()
    selected = torch.argmax(logits, dim=1)
    batch = torch.arange(proposals.shape[0], device=proposals.device)
    reference = {"grpo_ref_trajectory": proposals[batch, selected].detach()}
    if with_logprobs:
        # Keep the K axis so the log-prob is written against the same [batch, steps, K, poses, 3]
        # layout the group's is -- here K is 1, but `chain_logprobs` reads that axis either way.
        reference["grpo_ref_logprobs"] = trajectory_decoder.grpo_logprobs(
            chain[batch, :, selected].unsqueeze(2),
            rollout["grpo_timesteps"],
            anchors[batch, selected].unsqueeze(1),
            ref_vlm_hidden_state,
            ego_status_feature,
        )
    return reference
