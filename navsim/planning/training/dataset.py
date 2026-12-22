from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
from pathlib import Path
import logging
import pickle
import gzip
import os
import numpy as np

import torch
from tqdm import tqdm

from navsim.common.dataloader import SceneLoader
from navsim.planning.training.abstract_feature_target_builder import AbstractFeatureBuilder, AbstractTargetBuilder

logger = logging.getLogger(__name__)


# One frame at 2 Hz, plus slack, in the microseconds navsim stamps its frames with. The same bound
# as ``ECReferenceCache``'s ``max_time_gap``: past it the preceding sample is not the preceding
# frame, so the transition reward would be comparing two plans a second or more apart.
_EC_REFERENCE_MAX_FRAME_GAP_US = 550_000


@dataclass(frozen=True)
class VlmCacheSpec:
    cache_root: Path
    feature_name: str
    hidden_key: str


def load_feature_target_from_pickle(path: Path) -> Dict[str, torch.Tensor]:
    """Helper function to load pickled feature/target from path."""
    with gzip.open(path, "rb") as f:
        data_dict: Dict[str, torch.Tensor] = pickle.load(f)
    return data_dict


def dump_feature_target_to_pickle(path: Path, data_dict: Dict[str, torch.Tensor]) -> None:
    """Helper function to save feature/target to pickle."""
    # Use compresslevel = 1 to compress the size but also has fast write and read.
    with gzip.open(path, "wb", compresslevel=1) as f:
        pickle.dump(data_dict, f)


def _config_bool(config: Any, key: str, default: bool = False) -> bool:
    value = getattr(config, key, default)
    if isinstance(value, str):
        return value.lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _find_vlm_cache_spec(feature_builders: List[AbstractFeatureBuilder]) -> Optional[VlmCacheSpec]:
    for builder in feature_builders:
        config = getattr(builder, "_config", None)
        if config is None or not _config_bool(config, "use_vlm_feature_cache", False):
            continue

        cache_root = getattr(config, "vlm_feature_cache_path", "")
        if not cache_root:
            raise ValueError(
                "agent.config.vlm_feature_cache_path must be set when "
                "use_vlm_feature_cache=True"
            )

        feature_name = getattr(config, "vlm_feature_cache_name", "internvl_feature")
        hidden_key = getattr(config, "vlm_hidden_key", "last_hidden_state")
        cache_format = str(getattr(config, "vlm_feature_cache_format", "gz")).lower()
        if cache_format != "gz":
            raise ValueError(
                f"Unsupported vlm_feature_cache_format: {cache_format}. Expected 'gz'."
            )
        return VlmCacheSpec(
            cache_root=Path(str(cache_root)),
            feature_name=str(feature_name),
            hidden_key=str(hidden_key),
        )

    return None


def _to_float_tensor(value: Any) -> torch.Tensor:
    tensor = value if torch.is_tensor(value) else torch.as_tensor(value)
    return tensor.detach().float()


def _normalise_vlm_hidden_state(hidden_state: Any) -> torch.Tensor:
    hidden_state_tensor = _to_float_tensor(hidden_state)
    if hidden_state_tensor.ndim == 1:
        hidden_state_tensor = hidden_state_tensor.unsqueeze(0)
    return hidden_state_tensor


def _load_gz_vlm_cache(
    spec: VlmCacheSpec,
    log_name: str,
    token: str,
) -> Dict[str, torch.Tensor]:
    cache_file = spec.cache_root / log_name / token / f"{spec.feature_name}.gz"
    if not cache_file.is_file():
        raise FileNotFoundError(
            f"VLM cache file not found for sample (log={log_name}, token={token}): {cache_file}"
        )

    with gzip.open(cache_file, "rb") as f:
        cache_data = pickle.load(f)

    if spec.hidden_key not in cache_data:
        raise KeyError(
            f"Key '{spec.hidden_key}' not found in VLM cache {cache_file}. "
            f"Available keys: {list(cache_data.keys())}"
        )

    return {"vlm_hidden_state": _normalise_vlm_hidden_state(cache_data[spec.hidden_key])}


def _load_vlm_cache_features(
    spec: VlmCacheSpec,
    log_name: str,
    token: str,
) -> Dict[str, torch.Tensor]:
    return _load_gz_vlm_cache(spec, log_name, token)


def _maybe_add_vlm_cache_features(
    features: Dict[str, torch.Tensor],
    vlm_cache_spec: Optional[VlmCacheSpec],
    log_name: str,
    token: str,
) -> None:
    if vlm_cache_spec is None:
        return

    cache_features = _load_vlm_cache_features(vlm_cache_spec, log_name, token)
    for key, value in cache_features.items():
        if key not in features:
            features[key] = value


def _maybe_add_ref_vlm_cache_features(
    features: Dict[str, torch.Tensor],
    vlm_cache_spec: Optional[VlmCacheSpec],
    log_name: str,
    token: str,
    ref_token: Optional[str],
) -> None:
    """Load the previous observation frame's VLM hidden state, under its own key.

    The VLM itself is frozen and its cache is per token, so the on-policy EC reference frame costs
    no forward through it -- only a second read. Reusing ``vlm_hidden_state``'s key is not an
    option: the reference and the deployed frame are run in the same model call.

    ``ref_token`` is None wherever the sample has no preceding one -- the first sample of a log, or
    one separated from it by more than one frame. Those samples are exactly the ones the reward
    waives EC on, but the model still rolls a reference out for every sample in the batch, and it
    cannot be handed a key some of them do not have. The sample's own hidden state is the fallback:
    it is a real context of a real frame rather than padding, and the trajectory it produces is
    discarded at scoring time along with the rest of the waived sample.
    """
    if vlm_cache_spec is None:
        return
    if ref_token is None:
        ref_token = token
    features["ref_vlm_hidden_state"] = _load_vlm_cache_features(
        vlm_cache_spec, log_name, ref_token
    )["vlm_hidden_state"]


def _policy_reference_enabled(builders: List[AbstractFeatureBuilder]) -> bool:
    """Whether the agent config asks the EC reward for the live policy's own previous frame."""
    for builder in builders:
        grpo = getattr(getattr(builder, "_config", None), "grpo", None)
        if grpo is not None and str(grpo.get("reward_ec_reference", "stage2")).lower() == "policy":
            return True
    return False


def _load_builder_cache(
    builders: List[AbstractFeatureBuilder],
    token_path: Path,
) -> Dict[str, torch.Tensor]:
    data: Dict[str, torch.Tensor] = {}
    for builder in builders:
        data_dict_path = token_path / (builder.get_unique_name() + ".gz")
        data.update(load_feature_target_from_pickle(data_dict_path))
    return data


def _load_target_cache(
    builders: List[AbstractTargetBuilder],
    token_path: Path,
) -> Dict[str, torch.Tensor]:
    data: Dict[str, torch.Tensor] = {}
    for builder in builders:
        data_dict_path = token_path / (builder.get_unique_name() + ".gz")
        data.update(load_feature_target_from_pickle(data_dict_path))
    return data


def _temporal_ec_cache_for_builders(builders):
    for builder in builders:
        config = getattr(builder, "_config", None)
        path = getattr(config, "temporal_ec_cache_path", None) if config is not None else None
        if path:
            cache_path = Path(str(path))
            if not cache_path.is_file():
                raise FileNotFoundError(f"temporal_ec_cache_path does not exist: {cache_path}")
            with np.load(cache_path, allow_pickle=False) as data:
                version = int(data["cache_version"]) if "cache_version" in data else 1
                if version < 2 or str(data.get("coordinate_frame", "")) != "current_ego":
                    raise ValueError(
                        f"temporal EC cache {cache_path} uses an incompatible coordinate frame; "
                        "it must store trajectories in the current_ego frame (cache_version >= 2)"
                    )
                return {
                    token: (trajectory, bool(valid))
                    for token, trajectory, valid in zip(
                        data["tokens"].astype(str), data["previous_trajectory"], data["valid"]
                    )
                }
    return None


def _attach_temporal_ec_target(targets, token, cache):
    if cache is None:
        return
    record = cache.get(str(token))
    if record is None:
        targets["previous_trajectory"] = torch.zeros_like(targets["trajectory"])
        targets["temporal_ec_valid"] = torch.tensor(False)
    else:
        trajectory, valid = record
        targets["previous_trajectory"] = torch.as_tensor(trajectory, dtype=torch.float32)
        targets["temporal_ec_valid"] = torch.tensor(valid)


class CacheOnlyDataset(torch.utils.data.Dataset):
    """Dataset wrapper for feature/target datasets from cache only."""

    def __init__(
        self,
        cache_path: str,
        feature_builders: List[AbstractFeatureBuilder],
        target_builders: List[AbstractTargetBuilder],
        log_names: Optional[List[str]] = None,
    ):
        """
        Initializes the dataset module.
        :param cache_path: directory to cache folder
        :param feature_builders: list of feature builders
        :param target_builders: list of target builders
        :param log_names: optional list of log folder to consider, defaults to None
        """
        super().__init__()
        assert Path(cache_path).is_dir(), f"Cache path {cache_path} does not exist!"
        self._cache_path = Path(cache_path)

        if log_names is not None:
            self.log_names = [Path(log_name) for log_name in log_names if (self._cache_path / log_name).is_dir()]
        else:
            self.log_names = [log_name for log_name in self._cache_path.iterdir()]

        self._feature_builders = feature_builders
        self._target_builders = target_builders
        self._vlm_cache_spec = _find_vlm_cache_spec(self._feature_builders)
        self._valid_cache_paths: Dict[str, Path] = self._load_valid_caches(
            cache_path=self._cache_path,
            feature_builders=self._feature_builders,
            target_builders=self._target_builders,
            log_names=self.log_names,
        )
        self.tokens = list(self._valid_cache_paths.keys())
        self._temporal_ec_cache = _temporal_ec_cache_for_builders(self._feature_builders)
        # The policy-reference arm needs the observation frame before each sample, and this wrapper
        # cannot name it: it holds cached tensors, not the scene, so it has no token -> previous
        # token map to look that frame's VLM cache entry up by. A missing key is not a crash --
        # `vlm_hidden_state` is optional everywhere it is read -- it is a reference conditioned on
        # nothing, i.e. ID 2/3 quietly becoming a different experiment. Refuse instead of training it.
        if _policy_reference_enabled(self._feature_builders):
            raise ValueError(
                "grpo.reward_ec_reference=policy needs the SceneLoader path "
                "(use_cache_without_dataset=false); CacheOnlyDataset cannot resolve the previous "
                "frame's VLM cache entry."
            )

    def __len__(self) -> int:
        """
        :return: number of samples to load
        """
        return len(self.tokens)

    def __getitem__(self, idx: int) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """
        Loads and returns pair of feature and target dict from data.
        :param idx: index of sample to load.
        :return: tuple of feature and target dictionary
        """
        token = self.tokens[idx]
        features, targets = self._load_scene_with_token(token)
        _attach_temporal_ec_target(targets, token, self._temporal_ec_cache)
        return features, targets

    @staticmethod
    def _load_valid_caches(
        cache_path: Path,
        feature_builders: List[AbstractFeatureBuilder],
        target_builders: List[AbstractTargetBuilder],
        log_names: List[Path],
    ) -> Dict[str, Path]:
        """
        Helper method to load valid cache paths.
        :param cache_path: directory of training cache folder
        :param feature_builders: list of feature builders
        :param target_builders: list of target builders
        :param log_names: list of log paths to load
        :return: dictionary of tokens and sample paths as keys / values
        """

        valid_cache_paths: Dict[str, Path] = {}

        for log_name in tqdm(log_names, desc="Loading Valid Caches"):
            log_path = cache_path / log_name
            for token_path in log_path.iterdir():
                # found_caches: List[bool] = []
                # for builder in feature_builders + target_builders:
                #     data_dict_path = token_path / (builder.get_unique_name() + ".gz")
                #     found_caches.append(data_dict_path.is_file())
                # if all(found_caches):
                valid_cache_paths[token_path.name] = token_path

        return valid_cache_paths

    def _load_scene_with_token(self, token: str) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """
        Helper method to load sample tensors given token
        :param token: unique string identifier of sample
        :return: tuple of feature and target dictionaries
        """

        token_path = self._valid_cache_paths[token]

        features = _load_builder_cache(self._feature_builders, token_path)
        _maybe_add_vlm_cache_features(
            features=features,
            vlm_cache_spec=self._vlm_cache_spec,
            log_name=token_path.parent.name,
            token=token,
        )
        _maybe_add_ref_vlm_cache_features(
            features=features,
            vlm_cache_spec=self._vlm_cache_spec,
            log_name=token_path.parent.name,
            token=token,
            ref_token=None,
        )

        targets = _load_target_cache(self._target_builders, token_path)
        return features, targets


class Dataset(torch.utils.data.Dataset):
    def __init__(
        self,
        scene_loader: SceneLoader,
        feature_builders: List[AbstractFeatureBuilder],
        target_builders: List[AbstractTargetBuilder],
        cache_path: Optional[str] = None,
        force_cache_computation: bool = False,
        append_token_to_batch: bool = False,
    ):
        super().__init__()
        self._scene_loader = scene_loader
        self._feature_builders = feature_builders
        self._target_builders = target_builders
        self._vlm_cache_spec = _find_vlm_cache_spec(self._feature_builders)

        self._cache_path: Optional[Path] = Path(cache_path) if cache_path else None
        self._force_cache_computation = force_cache_computation
        self._valid_cache_paths: Dict[str, Path] = self._load_valid_caches(
            self._cache_path, feature_builders, target_builders
        )
        self.append_token_to_batch = append_token_to_batch
        self._temporal_ec_cache = _temporal_ec_cache_for_builders(self._feature_builders)
        self._previous_tokens = (
            self._build_previous_tokens() if _policy_reference_enabled(self._feature_builders) else {}
        )
        if self._cache_path is not None:
            self.cache_dataset()

    def _build_previous_tokens(self) -> Dict[str, str]:
        """token -> the token of the sample immediately before it in the same log, one frame back.

        This is ``ECReferenceCache.__init__``'s rule, restated: group the samples by log, sort them
        by time, and pair each with the one in front of it, as long as a single frame separates
        them. It has to be that rule and not "the previous frame in this sample's window" -- the
        two are not the same thing. navtest keeps 17.3% of its frames, so for one sample in six the
        frame before it is not a sample at all, and the reward waives EC there (the reference cache
        has no pair for it either). Reading that frame's token anyway would look up a VLM cache
        entry that does not exist, and the missing entry raises.

        The key is the *sample* frame's timestamp, which is what the cache pairs on -- it stores
        each row's ``start_time``, and that column is the sample frame's stamp to the microsecond,
        not its window's first frame. The two orderings happen to agree on every window navsim
        builds, but only one of them is the rule the published cache was built with.
        """
        scenes = self._scene_loader.scene_frames_dicts
        by_log: Dict[str, List[Tuple[int, str]]] = {}
        for token, frames in scenes.items():
            index = next((i for i, frame in enumerate(frames) if frame["token"] == token), None)
            if index is None:
                continue
            by_log.setdefault(frames[0]["log_name"], []).append(
                (frames[index]["timestamp"], token)
            )

        previous: Dict[str, str] = {}
        for records in by_log.values():
            records.sort()
            for (previous_time, previous_token), (current_time, current_token) in zip(
                records, records[1:]
            ):
                if 0 < current_time - previous_time <= _EC_REFERENCE_MAX_FRAME_GAP_US:
                    previous[current_token] = previous_token
        return previous

    @staticmethod
    def _load_valid_caches(
        cache_path: Optional[Path],
        feature_builders: List[AbstractFeatureBuilder],
        target_builders: List[AbstractTargetBuilder],
    ) -> Dict[str, Path]:
        """
        Helper method to load valid cache paths.
        :param cache_path: directory of training cache folder
        :param feature_builders: list of feature builders
        :param target_builders: list of target builders
        :return: dictionary of tokens and sample paths as keys / values
        """

        valid_cache_paths: Dict[str, Path] = {}

        if (cache_path is not None) and cache_path.is_dir():
            for log_path in cache_path.iterdir():
                for token_path in log_path.iterdir():
                    found_caches: List[bool] = []
                    for builder in feature_builders + target_builders:
                        data_dict_path = token_path / (builder.get_unique_name() + ".gz")
                        found_caches.append(data_dict_path.is_file())
                    if all(found_caches):
                        valid_cache_paths[token_path.name] = token_path

        return valid_cache_paths

    def _cache_scene_with_token(self, token: str) -> None:
        """
        Helper function to compute feature / targets and save in cache.
        :param token: unique identifier of scene to cache
        """

        scene = self._scene_loader.get_scene_from_token(token)
        agent_input = scene.get_agent_input()

        metadata = scene.scene_metadata
        token_path = self._cache_path / metadata.log_name / metadata.initial_token
        os.makedirs(token_path, exist_ok=True)

        for builder in self._feature_builders:
            data_dict_path = token_path / (builder.get_unique_name() + ".gz")
            data_dict = builder.compute_features(agent_input)
            dump_feature_target_to_pickle(data_dict_path, data_dict)

        for builder in self._target_builders:
            data_dict_path = token_path / (builder.get_unique_name() + ".gz")
            data_dict = builder.compute_targets(scene)
            dump_feature_target_to_pickle(data_dict_path, data_dict)

        self._valid_cache_paths[token] = token_path

    def _load_scene_with_token(self, token: str) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """
        Helper function to load feature / targets from cache.
        :param token:  unique identifier of scene to load
        :return: tuple of feature and target dictionaries
        """

        token_path = self._valid_cache_paths[token]

        features = _load_builder_cache(self._feature_builders, token_path)
        _maybe_add_vlm_cache_features(
            features=features,
            vlm_cache_spec=self._vlm_cache_spec,
            log_name=token_path.parent.name,
            token=token,
        )

        targets = _load_target_cache(self._target_builders, token_path)
        return features, targets

    def cache_dataset(self) -> None:
        """Caches complete dataset into cache folder."""

        assert self._cache_path is not None, "Dataset did not receive a cache path!"
        os.makedirs(self._cache_path, exist_ok=True)

        # determine tokens to cache
        if self._force_cache_computation:
            tokens_to_cache = self._scene_loader.tokens
        else:
            tokens_to_cache = set(self._scene_loader.tokens) - set(self._valid_cache_paths.keys())
            tokens_to_cache = list(tokens_to_cache)
            logger.info(
                f"""
                Starting caching of {len(tokens_to_cache)} tokens.
                Note: Caching tokens within the training loader is slow. Only use it with a small number of tokens.
                You can cache large numbers of tokens using the `run_dataset_caching.py` python script.
                """
            )

        for token in tqdm(tokens_to_cache, desc="Caching Dataset"):
            self._cache_scene_with_token(token)

    def __len__(self) -> int:
        """
        :return: number of samples to load
        """
        return len(self._scene_loader)

    def __getitem__(self, idx: int) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], str]:
        """
        Get features or targets either from cache or computed on-the-fly.
        :param idx: index of sample to load.
        :return: tuple of feature and target dictionary
        """

        token = self._scene_loader.tokens[idx]
        features: Dict[str, torch.Tensor] = {}
        targets: Dict[str, torch.Tensor] = {}

        if self._cache_path is not None:
            assert (
                token in self._valid_cache_paths.keys()
            ), f"The token {token} has not been cached yet, please call cache_dataset first!"

            features, targets = self._load_scene_with_token(token)
        else:
            scene = self._scene_loader.get_scene_from_token(self._scene_loader.tokens[idx])
            agent_input = scene.get_agent_input()
            for builder in self._feature_builders:
                features.update(builder.compute_features(agent_input))
            _maybe_add_vlm_cache_features(
                features=features,
                vlm_cache_spec=self._vlm_cache_spec,
                log_name=scene.scene_metadata.log_name,
                token=scene.scene_metadata.initial_token,
            )
            _maybe_add_ref_vlm_cache_features(
                features=features,
                vlm_cache_spec=self._vlm_cache_spec,
                log_name=scene.scene_metadata.log_name,
                token=token,
                ref_token=self._previous_tokens.get(token),
            )
            for builder in self._target_builders:
                targets.update(builder.compute_targets(scene))

        _attach_temporal_ec_target(targets, token, self._temporal_ec_cache)

        features["scenario_token"] = token
        if self.append_token_to_batch:
            return features, targets, token
        return features, targets
