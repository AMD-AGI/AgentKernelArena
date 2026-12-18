from __future__ import annotations

import pytest

from src.eval_tools.config import EvalToolsConfig, merge_task_tool_config


def _run_config() -> EvalToolsConfig:
    return EvalToolsConfig.from_mapping(
        {
            "evaluation_tools": {
                "policy": "required",
                "enabled": ["gpu_asan"],
                "timeout_s": 100,
                "tools": {
                    "gpu_asan": {
                        "runtime_ref": "image@sha256:abc",
                        "options": {},
                    }
                },
            }
        }
    )


def test_task_can_add_adapter_argv_but_not_change_policy_or_image() -> None:
    merged = merge_task_tool_config(
        _run_config(),
        {
            "evaluation_tools": {
                "tools": {
                    "gpu_asan": {
                        "timeout_s": 40,
                        "options": {"command": ["python3", "asan_case.py"]},
                    }
                }
            }
        },
    )
    tool = merged.tools[0]
    assert merged.policy.value == "required"
    assert tool.runtime_ref == "image@sha256:abc"
    assert tool.timeout_s == 40
    assert tool.options["positive_control_required"] is True
    assert tool.options["command"] == ["python3", "asan_case.py"]


def test_task_cannot_disable_required_positive_control_through_options() -> None:
    with pytest.raises(ValueError, match="reserved options"):
        merge_task_tool_config(
            _run_config(),
            {
                "evaluation_tools": {
                    "tools": {
                        "gpu_asan": {
                            "options": {"positive_control_required": False}
                        }
                    }
                }
            },
        )


def test_run_cannot_override_framework_positive_control_state() -> None:
    with pytest.raises(ValueError, match="reserved framework keys"):
        EvalToolsConfig.from_mapping(
            {
                "evaluation_tools": {
                    "positive_control": "required",
                    "enabled": ["gpu_asan"],
                    "tools": {
                        "gpu_asan": {
                            "options": {"positive_control_required": False}
                        }
                    },
                }
            }
        )


def test_runtime_asset_paths_are_reserved_at_run_and_task_levels() -> None:
    with pytest.raises(ValueError, match="asan_runtime_dir"):
        EvalToolsConfig.from_mapping(
            {
                "evaluation_tools": {
                    "enabled": ["gpu_asan"],
                    "tools": {
                        "gpu_asan": {"options": {"asan_runtime_dir": "/fake"}}
                    },
                }
            }
        )
    with pytest.raises(ValueError, match="reserved options"):
        merge_task_tool_config(
            _run_config(),
            {
                "evaluation_tools": {
                    "tools": {
                        "gpu_asan": {"options": {"asan_runtime_dir": "/fake"}}
                    }
                }
            },
        )


@pytest.mark.parametrize(
    ("tool", "key"),
    [
        ("rocjitsu_waitcheck", "waitcheck_binary"),
        ("rocjitsu_waitcheck", "waitcheck_capi_wrapper"),
        ("rocjitsu_consan", "consan_hook"),
    ],
)
def test_native_sanitizer_runtime_assets_are_reserved(tool, key) -> None:
    with pytest.raises(ValueError, match=key):
        EvalToolsConfig.from_mapping(
            {
                "evaluation_tools": {
                    "enabled": [tool],
                    "tools": {tool: {"options": {key: "/candidate/fake"}}},
                }
            }
        )


def test_enabled_true_expands_to_every_builtin_tool() -> None:
    parsed = EvalToolsConfig.from_mapping(
        {"evaluation_tools": {"enabled": True}}
    )
    assert parsed.enabled == (
        "triton_fpsan",
        "gpu_asan",
        "rocjitsu",
        "rocjitsu_waitcheck",
        "rocjitsu_consan",
        "hip_fpsan",
        "page_fault_guard",
        "csan",
        "tilelens",
        "volta",
    )


def test_host_selected_tool_subset_is_authoritative(monkeypatch) -> None:
    monkeypatch.setenv("AKA_EVAL_TOOLS_SELECTED", "rocjitsu,gpu-asan")
    parsed = EvalToolsConfig.from_mapping(
        {
            "evaluation_tools": {
                "enabled": ["triton_fpsan"],
                "tools": {},
            }
        }
    )
    assert parsed.enabled == ("rocjitsu", "gpu_asan")


def test_host_selected_image_id_is_part_of_parsed_config(monkeypatch) -> None:
    monkeypatch.setenv("AKA_EVAL_TOOL_RUNTIME_REF_GPU_ASAN", "sha256:selected")
    parsed = EvalToolsConfig.from_mapping(
        {"evaluation_tools": {"enabled": ["gpu_asan"]}}
    )
    assert parsed.tools[0].runtime_ref == "sha256:selected"


def test_explicit_runtime_ref_must_match_host_selected_image(monkeypatch) -> None:
    monkeypatch.setenv("AKA_EVAL_TOOL_RUNTIME_REF_GPU_ASAN", "sha256:selected")
    with pytest.raises(ValueError, match="does not match selected"):
        EvalToolsConfig.from_mapping(
            {
                "evaluation_tools": {
                    "enabled": ["gpu_asan"],
                    "tools": {
                        "gpu_asan": {"runtime_ref": "sha256:different"}
                    },
                }
            }
        )


@pytest.mark.parametrize(
    "section",
    [
        {"polciy": "required"},
        {
            "enabled": ["gpu_asan"],
            "tools": {"gpu_asan": {"runtime_reff": "sha256:typo"}},
        },
    ],
)
def test_unknown_run_and_tool_fields_fail_closed(section) -> None:
    with pytest.raises(ValueError, match="unknown fields"):
        EvalToolsConfig.from_mapping({"evaluation_tools": section})


@pytest.mark.parametrize("timeout", [0, 3601, 1.5, "30", True])
def test_run_timeout_must_match_worker_contract(timeout) -> None:
    with pytest.raises(ValueError, match="timeout"):
        EvalToolsConfig.from_mapping(
            {
                "evaluation_tools": {
                    "enabled": ["gpu_asan"],
                    "timeout_s": timeout,
                }
            }
        )


def test_full_run_config_without_evaluation_tools_remains_disabled() -> None:
    parsed = EvalToolsConfig.from_mapping(
        {"agent": {"template": "codex"}, "target_gpu_model": "MI355X"}
    )
    assert parsed.enabled == ()


def test_unknown_enabled_tool_and_conflicting_identity_fail_closed() -> None:
    with pytest.raises(ValueError, match="unknown tool"):
        EvalToolsConfig.from_mapping(
            {"evaluation_tools": {"enabled": ["gpu_assan"]}}
        )
    with pytest.raises(ValueError, match="conflicting runtime identities"):
        EvalToolsConfig.from_mapping(
            {
                "evaluation_tools": {
                    "enabled": ["gpu_asan"],
                    "tools": {
                        "gpu_asan": {
                            "runtime_ref": "sha256:one",
                            "image_digest": "sha256:two",
                        }
                    },
                }
            }
        )


def test_hyphenated_tool_mapping_is_normalized_without_losing_options() -> None:
    parsed = EvalToolsConfig.from_mapping(
        {
            "evaluation_tools": {
                "enabled": ["gpu-asan"],
                "tools": {"gpu-asan": {"timeout_s": 17}},
            }
        }
    )
    assert parsed.tools[0].name == "gpu_asan"
    assert parsed.tools[0].timeout_s == 17

    with pytest.raises(ValueError, match="duplicate normalized tool"):
        EvalToolsConfig.from_mapping(
            {
                "evaluation_tools": {
                    "tools": {"gpu_asan": {}, "gpu-asan": {}},
                }
            }
        )


def test_known_dormant_adapter_is_validated_but_never_planned():
    from src.eval_tools.config import build_evaluation_plan
    from src.eval_tools.task_profile import resolve_task_profile

    merged = merge_task_tool_config(_run_config(), {
        "evaluation_tools": {"tools": {
            "gpu-asan": {"options": {"command": ["python3", "scripts/memory.py"]}},
            "rocjitsu": {"timeout_s": 300, "options": {"capsule": "not-created/capsule.json"}},
        }},
    })
    assert merged.enabled == ("gpu_asan",)
    assert merged.tools[0].options["command"][-1] == "scripts/memory.py"
    plan = build_evaluation_plan(
        config=merged, profile=resolve_task_profile({"task_type": "hip2hip", "source_file_path": ["kernel.hip"]}),
        plugin_versions={"gpu_asan": "1"},
    )
    assert [tool.tool for tool in plan.tools] == ["gpu_asan"]
    disabled = merge_task_tool_config(EvalToolsConfig.disabled(), {
        "evaluation_tools": {"tools": {"rocjitsu": {"options": {"capsule": "missing.json"}}}},
    })
    assert disabled.enabled == ()


@pytest.mark.parametrize("item", [
    {"runtime_ref": "other-image"}, {"policy": "advisory"},
    {"timeout_s": 0}, {"timeout_s": True}, {"options": []},
    {"options": None}, {"options": {"command": "python check.py"}},
    {"options": {"command": []}}, {"options": {"command": [1]}},
    {"options": {"commmand": ["true"]}},
    {"options": {"positive_control_required": False}},
    {"options": {"timeout_s": 999}},
    {"options": {"asan_runtime_dir": "/fake"}},
])
def test_malformed_dormant_adapter_rejected(item):
    with pytest.raises(ValueError):
        merge_task_tool_config(EvalToolsConfig.disabled(), {
            "evaluation_tools": {"tools": {"gpu_asan": item}},
        })


@pytest.mark.parametrize("section", [None, False, [], {"tools": []}, {"tools": None},
    {"enabled": ["gpu_asan"]}, {"policy": "advisory"},
    {"runtime_profile": "other"}, {"timeout_s": 999},
    {"tools": {"gpu_assan": {}}}, {"tools": {"gpu_asan": {}, "gpu-asan": {}}},
])
def test_task_registration_cannot_relax_run_or_hide_malformed_configuration(section):
    with pytest.raises(ValueError):
        merge_task_tool_config(EvalToolsConfig.disabled(), {"evaluation_tools": section})


@pytest.mark.parametrize("options", [
    {"command": "python check.py"}, {"commmand": ["python"]},
    {"positive_control_required": False}, {"attestation_path": "bad\x00path"},
])
def test_run_dormant_options_are_also_validated(options):
    with pytest.raises(ValueError):
        EvalToolsConfig.from_mapping({"evaluation_tools": {
            "enabled": [], "tools": {"gpu_asan": {"options": options}},
        }})


def test_activating_dormant_adapter_applies_the_run_deadline():
    task = {"evaluation_tools": {"tools": {"gpu_asan": {"timeout_s": 101}}}}
    assert merge_task_tool_config(EvalToolsConfig.disabled(), task).enabled == ()
    with pytest.raises(ValueError, match="must be in"):
        merge_task_tool_config(_run_config(), task)


@pytest.mark.parametrize("budget", [0, -5, True, "900", 9.5, 10**9, 1, 10, 29])
def test_volta_analysis_budget_must_be_an_integer_long_enough_to_analyse(budget):
    with pytest.raises(ValueError, match="analysis_budget_s"):
        merge_task_tool_config(EvalToolsConfig.disabled(), {
            "evaluation_tools": {"tools": {"volta": {"options": {"analysis_budget_s": budget}}}},
        })


@pytest.mark.parametrize("budget", [30, 600])
def test_volta_analysis_budget_accepts_a_usable_integer(budget):
    merge_task_tool_config(EvalToolsConfig.disabled(), {
        "evaluation_tools": {"tools": {"volta": {"options": {"analysis_budget_s": budget}}}},
    })
