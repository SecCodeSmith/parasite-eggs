"""Tests for parasite_eggs.training (spec: detector-training).

Contract notes recorded here:
- GPU fields of environment.json come from the GpuInfo returned by
  training.require_cuda (null when device is "cpu").
- resume() is not asserted to call require_cuda (the contract is silent).
- Ultralytics is never started: every train()/resume() call uses a fake factory.
Modules are imported inside tests so a missing module fails each test alone.
"""

import hashlib
import importlib
import json
import logging
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from parasite_eggs.__main__ import main

DATASET_YAML_TEXT = "path: .\ntrain: images/train\nval: images/val\nnc: 1\nnames: [egg]\n"
ENVIRONMENT_KEYS = {"python", "platform", "torch", "cuda", "ultralytics", "gpu_name", "gpu_vram_gb"}
SCRATCH_DEFAULTS = {
    "model": "yolo26s.yaml",
    "epochs": 300,
    "patience": 50,
    "imgsz": 640,
    "batch": 16,
    "amp": True,
    "cache": "ram",
    "workers": 8,
    "seed": 42,
    "deterministic": True,
    "flipud": 0.5,
    "save_period": 10,
    "pretrained": False,
}


def training_module():
    return importlib.import_module("parasite_eggs.training")


def gpu_module():
    return importlib.import_module("parasite_eggs.gpu")


class FakeYolo:
    """Records the model spec and train kwargs; mimics Ultralytics run-folder naming."""

    def __init__(self, spec, runs_root: Path):
        self.spec = spec
        self.runs_root = runs_root
        self.train_kwargs = None
        self.trainer = None

    def train(self, **kwargs):
        self.train_kwargs = kwargs
        if kwargs.get("resume"):
            return None
        run_dir = self._new_run_dir(kwargs["name"], exist_ok=kwargs["exist_ok"])
        (run_dir / "weights").mkdir(parents=True)
        (run_dir / "weights" / "last.pt").write_bytes(b"fake-weights")
        (run_dir / "results.csv").write_text("epoch\n1\n")
        self.trainer = SimpleNamespace(save_dir=run_dir)
        return None

    def _new_run_dir(self, name: str, exist_ok: bool) -> Path:
        candidate = self.runs_root / name
        suffix = 2
        while candidate.exists() and not exist_ok:
            candidate = self.runs_root / f"{name}{suffix}"
            suffix += 1
        return candidate


class FactoryRecorder:
    def __init__(self, runs_root: Path):
        self.runs_root = runs_root
        self.created: list[FakeYolo] = []

    def __call__(self, spec):
        model = FakeYolo(spec, self.runs_root)
        self.created.append(model)
        return model


@pytest.fixture
def data_yaml(tmp_path) -> Path:
    path = tmp_path / "data" / "dataset.yaml"
    path.parent.mkdir()
    path.write_text(DATASET_YAML_TEXT)
    return path


@pytest.fixture
def runs_root(tmp_path) -> Path:
    return tmp_path / "runs"


@pytest.fixture
def factory(runs_root) -> FactoryRecorder:
    return FactoryRecorder(runs_root)


@pytest.fixture
def side_effects(monkeypatch):
    """Replace the GPU check and the Ultralytics sync switch; record their calls."""
    training = training_module()
    calls = {"require_cuda": [], "disable_sync": 0}

    def fake_require_cuda(device_index=0):
        calls["require_cuda"].append(device_index)
        return gpu_module().GpuInfo(
            device_index=device_index,
            name="Fake GPU",
            total_vram_gb=8.0,
            torch_version="2.6.0+cu124",
            cuda_version="12.4",
        )

    def fake_disable_sync():
        calls["disable_sync"] += 1

    monkeypatch.setattr(training, "require_cuda", fake_require_cuda)
    monkeypatch.setattr(training, "disable_ultralytics_sync", fake_disable_sync)
    return calls


def make_config(data_yaml: Path, runs_root: Path, **overrides):
    training = training_module()
    fields = {"data": str(data_yaml), "project": str(runs_root), "device": "cpu", "name": "scratch_test"}
    fields.update(overrides)
    return training.TrainingConfig(**fields)


# --- configuration -----------------------------------------------------------------


def test_default_config_file_matches_training_config_defaults():
    training = training_module()
    config = training.load_config()
    assert config == training.TrainingConfig()
    for field, expected in SCRATCH_DEFAULTS.items():
        assert getattr(config, field) == expected, field


def test_default_config_path_points_at_configs_yolo_scratch_yaml():
    training = training_module()
    assert training.DEFAULT_CONFIG_PATH.name == "yolo_scratch.yaml"
    assert training.DEFAULT_CONFIG_PATH.parent.name == "configs"
    assert training.DEFAULT_CONFIG_PATH.is_file()


def test_default_config_file_holds_exactly_the_training_config_defaults():
    training = training_module()
    on_disk = yaml.safe_load(training.DEFAULT_CONFIG_PATH.read_text())
    assert on_disk == asdict(training.TrainingConfig())


def test_overrides_are_applied():
    training = training_module()
    config = training.load_config(overrides={"epochs": 50, "imgsz": 640})
    assert config.epochs == 50
    assert config.imgsz == 640


def test_none_overrides_are_ignored():
    training = training_module()
    config = training.load_config(overrides={"epochs": None, "batch": None, "seed": 7})
    assert config.epochs == 300
    assert config.batch == 16
    assert config.seed == 7


def test_config_file_values_are_loaded(tmp_path):
    training = training_module()
    path = tmp_path / "custom.yaml"
    path.write_text("epochs: 12\nname: custom_run\n")
    config = training.load_config(path)
    assert config.epochs == 12
    assert config.name == "custom_run"
    assert config.patience == 50


def test_unknown_key_in_file_raises_value_error_naming_it(tmp_path):
    training = training_module()
    path = tmp_path / "bad.yaml"
    path.write_text("epochs: 5\nturbo_mode: true\n")
    with pytest.raises(ValueError, match="turbo_mode"):
        training.load_config(path)


def test_unknown_key_in_overrides_raises_value_error_naming_it():
    training = training_module()
    with pytest.raises(ValueError, match="warp_speed"):
        training.load_config(overrides={"warp_speed": 9})


def test_pretrained_true_with_architecture_yaml_is_rejected(tmp_path):
    training = training_module()
    path = tmp_path / "pretrained.yaml"
    path.write_text("pretrained: true\n")
    with pytest.raises(ValueError, match="weights file"):
        training.load_config(path)


def test_pretrained_true_in_overrides_with_architecture_yaml_is_rejected():
    training = training_module()
    with pytest.raises(ValueError, match="weights file"):
        training.load_config(overrides={"pretrained": True})


def test_weights_file_without_pretrained_flag_is_rejected_as_not_scratch():
    training = training_module()
    with pytest.raises(ValueError, match="scratch"):
        training.load_config(overrides={"model": "yolo26s.pt"})


def test_pretrained_variant_loads_from_weights_file():
    training = training_module()
    config = training.load_config(overrides={"model": "yolo26s.pt", "pretrained": True})
    assert config.pretrained is True
    assert config.model == "yolo26s.pt"
    assert training.ultralytics_train_kwargs(config)["pretrained"] is True


def test_shipped_pretrained_config_is_the_fine_tuning_variant():
    training = training_module()
    config = training.load_config(training.DEFAULT_CONFIG_PATH.parent / "yolo_pretrained.yaml")
    assert config.pretrained is True
    assert config.model == "yolo26s.pt"
    assert config.name == "yolo26s_pretrained"
    scratch = training.load_config()
    differing = {
        name for name in asdict(config) if getattr(config, name) != getattr(scratch, name)
    }
    assert differing == {"model", "pretrained", "name", "epochs"}


def test_pretrained_run_records_flag_and_weights_hash(data_yaml, runs_root, factory, side_effects, tmp_path, monkeypatch):
    training = training_module()
    monkeypatch.chdir(tmp_path)
    weights = tmp_path / "yolo26s.pt"
    weights.write_bytes(b"pretrained weights")
    config = make_config(data_yaml, runs_root, model="yolo26s.pt", pretrained=True)
    run_dir = training.train(config, yolo_factory=factory)
    run_config = json.loads((run_dir / "run_config.json").read_text())
    assert run_config["pretrained"] is True
    assert run_config["pretrained_weights_sha256"] == hashlib.sha256(b"pretrained weights").hexdigest()
    assert factory.created[0].train_kwargs["pretrained"] is True


@pytest.mark.parametrize("raw", ["false", "False"])
def test_cache_false_string_becomes_boolean_false(raw):
    training = training_module()
    assert training.load_config(overrides={"cache": raw}).cache is False


@pytest.mark.parametrize("raw", ["ram", "disk"])
def test_cache_modes_are_kept(raw):
    training = training_module()
    assert training.load_config(overrides={"cache": raw}).cache == raw


def test_apply_smoke_sets_one_epoch_small_fraction_and_no_cache():
    training = training_module()
    smoke = training.apply_smoke(training.TrainingConfig())
    assert smoke.epochs == 1
    assert smoke.fraction == 0.05
    assert smoke.cache is False
    assert smoke.imgsz == 640
    assert smoke.pretrained is False


def test_train_kwargs_exclude_model_and_force_scratch_and_fresh_folder():
    training = training_module()
    config = training.TrainingConfig()
    kwargs = training.ultralytics_train_kwargs(config)
    expected = {k: v for k, v in asdict(config).items() if k != "model"}
    expected["exist_ok"] = False
    assert "model" not in kwargs
    assert kwargs["exist_ok"] is False
    assert kwargs["pretrained"] is False
    assert kwargs == expected


# --- train() -----------------------------------------------------------------------


def test_from_scratch_run_is_recorded_as_such(data_yaml, runs_root, factory, side_effects):
    training = training_module()
    config = make_config(data_yaml, runs_root)
    run_dir = training.train(config, yolo_factory=factory)
    run_config = json.loads((run_dir / "run_config.json").read_text())
    assert run_config["pretrained"] is False
    assert run_config["pretrained_weights_sha256"] is None
    assert run_config["model"] == "yolo26s.yaml"
    assert factory.created[0].spec == "yolo26s.yaml"
    assert factory.created[0].spec.endswith(".yaml")
    assert factory.created[0].train_kwargs["pretrained"] is False


def test_train_returns_the_trainer_save_dir(data_yaml, runs_root, factory, side_effects):
    training = training_module()
    run_dir = training.train(make_config(data_yaml, runs_root), yolo_factory=factory)
    assert run_dir == runs_root / "scratch_test"
    assert (run_dir / "weights" / "last.pt").is_file()


def test_run_config_records_overridden_values_hash_and_wall_clock(data_yaml, runs_root, factory, side_effects):
    training = training_module()
    config = make_config(data_yaml, runs_root, epochs=50, imgsz=640)
    run_dir = training.train(config, yolo_factory=factory)
    run_config = json.loads((run_dir / "run_config.json").read_text())
    assert run_config["epochs"] == 50
    assert run_config["imgsz"] == 640
    assert run_config["seed"] == 42
    assert run_config["dataset_yaml_sha256"] == hashlib.sha256(data_yaml.read_bytes()).hexdigest()
    assert isinstance(run_config["wall_clock_seconds"], (int, float))
    assert run_config["wall_clock_seconds"] >= 0


def test_override_from_command_line_reaches_trainer_kwargs(data_yaml, runs_root, factory, side_effects):
    training = training_module()
    config = make_config(data_yaml, runs_root, epochs=50, imgsz=640)
    training.train(config, yolo_factory=factory)
    kwargs = factory.created[0].train_kwargs
    assert kwargs["epochs"] == 50
    assert kwargs["imgsz"] == 640
    assert kwargs["seed"] == 42
    assert kwargs["data"] == str(data_yaml)


def test_environment_json_has_required_keys_with_null_gpu_on_cpu(data_yaml, runs_root, factory, side_effects):
    training = training_module()
    run_dir = training.train(make_config(data_yaml, runs_root, device="cpu"), yolo_factory=factory)
    environment = json.loads((run_dir / "environment.json").read_text())
    assert ENVIRONMENT_KEYS <= set(environment)
    assert environment["gpu_name"] is None
    assert environment["gpu_vram_gb"] is None
    assert environment["python"]
    assert environment["torch"]
    assert environment["ultralytics"]


def test_environment_json_names_the_gpu_when_training_on_cuda(data_yaml, runs_root, factory, side_effects):
    training = training_module()
    run_dir = training.train(make_config(data_yaml, runs_root, device="0"), yolo_factory=factory)
    environment = json.loads((run_dir / "environment.json").read_text())
    assert environment["gpu_name"] == "Fake GPU"
    assert environment["gpu_vram_gb"] == pytest.approx(8.0)


def test_dataset_yaml_is_copied_into_the_run_folder(data_yaml, runs_root, factory, side_effects):
    training = training_module()
    run_dir = training.train(make_config(data_yaml, runs_root), yolo_factory=factory)
    assert (run_dir / "dataset.yaml").read_text() == DATASET_YAML_TEXT


def test_gpu_check_and_sync_switch_run_for_cuda_device(data_yaml, runs_root, factory, side_effects):
    training = training_module()
    training.train(make_config(data_yaml, runs_root, device="0"), yolo_factory=factory)
    assert side_effects["require_cuda"] == [0]
    assert side_effects["disable_sync"] == 1


def test_gpu_check_is_skipped_for_explicit_cpu_opt_in(data_yaml, runs_root, factory, side_effects):
    training = training_module()
    training.train(make_config(data_yaml, runs_root, device="cpu"), yolo_factory=factory)
    assert side_effects["require_cuda"] == []
    assert side_effects["disable_sync"] == 1


def test_missing_data_yaml_raises_before_factory_is_called(tmp_path, runs_root, factory, side_effects):
    training = training_module()
    missing = tmp_path / "nope" / "dataset.yaml"
    with pytest.raises(FileNotFoundError, match="dataset.yaml"):
        training.train(make_config(missing, runs_root), yolo_factory=factory)
    assert factory.created == []


def test_cuda_missing_propagates_and_factory_is_never_called(data_yaml, runs_root, factory, monkeypatch):
    training = training_module()
    gpu = gpu_module()

    def no_cuda(device_index=0):
        raise gpu.GpuUnavailableError("no CUDA")

    monkeypatch.setattr(training, "require_cuda", no_cuda)
    monkeypatch.setattr(training, "disable_ultralytics_sync", lambda: None)
    with pytest.raises(gpu.GpuUnavailableError):
        training.train(make_config(data_yaml, runs_root, device="0"), yolo_factory=factory)
    assert factory.created == []


def test_two_runs_with_the_same_name_never_overwrite(data_yaml, runs_root, factory, side_effects):
    training = training_module()
    config = make_config(data_yaml, runs_root)
    first_dir = training.train(config, yolo_factory=factory)
    first_snapshot = {p.name: p.read_bytes() for p in first_dir.rglob("*") if p.is_file()}

    second_dir = training.train(config, yolo_factory=factory)

    assert all(model.train_kwargs["exist_ok"] is False for model in factory.created)
    assert second_dir != first_dir
    assert {p.name: p.read_bytes() for p in first_dir.rglob("*") if p.is_file()} == first_snapshot
    assert (second_dir / "run_config.json").is_file()


# --- resume() ----------------------------------------------------------------------


def test_resume_trains_from_last_checkpoint_with_resume_flag(tmp_path, factory):
    training = training_module()
    run_dir = tmp_path / "runs" / "interrupted"
    (run_dir / "weights").mkdir(parents=True)
    last = run_dir / "weights" / "last.pt"
    last.write_bytes(b"checkpoint")
    result = training.resume(run_dir, yolo_factory=factory)
    assert result == run_dir
    assert factory.created[0].spec == str(last)
    assert factory.created[0].train_kwargs == {"resume": True}


def test_resume_without_last_checkpoint_raises_naming_it(tmp_path, factory):
    training = training_module()
    run_dir = tmp_path / "runs" / "empty"
    run_dir.mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="last.pt"):
        training.resume(run_dir, yolo_factory=factory)
    assert factory.created == []


# --- CLI ---------------------------------------------------------------------------


@pytest.fixture
def recorded_train(monkeypatch, tmp_path):
    training = training_module()
    configs = []

    def fake_train(config, **kwargs):
        configs.append(config)
        return tmp_path / "run"

    monkeypatch.setattr(training, "train", fake_train)
    return configs


def test_cli_flags_map_to_config_fields(recorded_train, data_yaml):
    argv = [
        "train", "--data", str(data_yaml), "--model", "custom.yaml", "--epochs", "50", "--patience", "9",
        "--imgsz", "512", "--batch", "8", "--workers", "2", "--cache", "disk", "--device", "cpu",
        "--name", "my_run", "--seed", "7",
    ]
    assert main(argv) == 0
    (config,) = recorded_train
    assert config.data == str(data_yaml)
    assert config.model == "custom.yaml"
    assert (config.epochs, config.patience, config.imgsz, config.batch) == (50, 9, 512, 8)
    assert (config.workers, config.cache, config.device) == (2, "disk", "cpu")
    assert (config.name, config.seed) == ("my_run", 7)
    assert config.pretrained is False


def test_cli_without_flags_uses_config_defaults(recorded_train):
    assert main(["train"]) == 0
    (config,) = recorded_train
    assert config == training_module().TrainingConfig()


def test_cli_cache_false_becomes_boolean(recorded_train):
    assert main(["train", "--cache", "false"]) == 0
    assert recorded_train[0].cache is False


def test_cli_smoke_applies_smoke_settings(recorded_train, data_yaml):
    assert main(["train", "--smoke", "--data", str(data_yaml), "--device", "cpu"]) == 0
    (config,) = recorded_train
    assert config.epochs == 1
    assert config.fraction == 0.05
    assert config.cache is False
    assert config.device == "cpu"
    assert config.data == str(data_yaml)


def test_cli_config_option_selects_another_file(recorded_train, tmp_path):
    custom = tmp_path / "custom.yaml"
    custom.write_text("epochs: 12\n")
    assert main(["train", "--config", str(custom), "--imgsz", "320"]) == 0
    assert recorded_train[0].epochs == 12
    assert recorded_train[0].imgsz == 320


def test_cli_resume_routes_to_resume_and_not_train(monkeypatch, recorded_train, tmp_path):
    training = training_module()
    resumed = []
    monkeypatch.setattr(training, "resume", lambda run_dir, **kwargs: resumed.append(run_dir) or run_dir)
    run_dir = tmp_path / "runs" / "interrupted"
    assert main(["train", "--resume", str(run_dir)] ) == 0
    assert resumed == [run_dir]
    assert recorded_train == []


def test_cli_returns_one_and_logs_when_cuda_is_missing(monkeypatch, caplog):
    training = training_module()
    gpu = gpu_module()

    def no_cuda(config, **kwargs):
        raise gpu.GpuUnavailableError("no CUDA: use --device cpu")

    monkeypatch.setattr(training, "train", no_cuda)
    with caplog.at_level(logging.ERROR):
        exit_code = main(["train"])
    assert exit_code == 1
    assert "no CUDA" in caplog.text


def test_cli_returns_one_when_resume_hits_missing_gpu(monkeypatch, caplog, tmp_path):
    training = training_module()
    gpu = gpu_module()

    def no_cuda(run_dir, **kwargs):
        raise gpu.GpuUnavailableError("no CUDA")

    monkeypatch.setattr(training, "resume", no_cuda)
    assert main(["train", "--resume", str(tmp_path)]) == 1


def test_resume_disables_ultralytics_sync(tmp_path, factory, side_effects):
    training = training_module()
    run_dir = tmp_path / "runs" / "interrupted"
    (run_dir / "weights").mkdir(parents=True)
    (run_dir / "weights" / "last.pt").write_bytes(b"checkpoint")
    training.resume(run_dir, yolo_factory=factory)
    assert side_effects["disable_sync"] == 1


def test_cli_smoke_without_name_uses_its_own_run_name(recorded_train, data_yaml):
    # A smoke run must not take the full run's default name (it would push the real run to "<name>2").
    assert main(["train", "--smoke", "--data", str(data_yaml), "--device", "cpu"]) == 0
    assert recorded_train[0].name == "smoke"


def test_cli_smoke_keeps_an_explicit_run_name(recorded_train, data_yaml):
    assert main(["train", "--smoke", "--name", "my_smoke", "--data", str(data_yaml), "--device", "cpu"]) == 0
    assert recorded_train[0].name == "my_smoke"


def _interrupted_run(tmp_path: Path, data_yaml: Path) -> Path:
    run_dir = tmp_path / "runs" / "interrupted"
    (run_dir / "weights").mkdir(parents=True)
    (run_dir / "weights" / "last.pt").write_bytes(b"checkpoint")
    (run_dir / "args.yaml").write_text(
        f"model: yolo26s.yaml\ndata: {data_yaml.as_posix()}\nepochs: 300\nimgsz: 640\nbatch: 16\n"
        "cache: ram\ndevice: '0'\npretrained: false\nlr0: 0.01\n",
        encoding="utf-8",
    )
    return run_dir


def test_resume_records_run_config_and_environment_for_a_killed_run(tmp_path, factory, side_effects, data_yaml):
    training = training_module()
    run_dir = _interrupted_run(tmp_path, data_yaml)

    training.resume(run_dir, yolo_factory=factory)

    run_config = json.loads((run_dir / "run_config.json").read_text())
    assert run_config["model"] == "yolo26s.yaml"
    assert run_config["epochs"] == 300
    assert run_config["pretrained"] is False
    assert run_config["resumed"] is True
    assert run_config["wall_clock_seconds"] >= 0
    assert "lr0" not in run_config
    assert json.loads((run_dir / "environment.json").read_text())["gpu_name"] == "Fake GPU"
    assert (run_dir / "dataset.yaml").read_text() == data_yaml.read_text()


def test_resume_adds_its_training_time_to_an_existing_run_config(tmp_path, factory, side_effects, data_yaml):
    training = training_module()
    run_dir = _interrupted_run(tmp_path, data_yaml)
    (run_dir / "run_config.json").write_text(json.dumps({"model": "yolo26s.yaml", "device": "0", "wall_clock_seconds": 100.0}))

    training.resume(run_dir, yolo_factory=factory)

    run_config = json.loads((run_dir / "run_config.json").read_text())
    assert run_config["wall_clock_seconds"] >= 100.0
    assert run_config["resumed"] is True
    assert run_config["model"] == "yolo26s.yaml"
