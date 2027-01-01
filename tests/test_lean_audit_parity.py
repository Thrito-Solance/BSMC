import json
from pathlib import Path

from bsmc_engine.core.gradient_adapter import quarantine_diagnostics
from bsmc_engine.core.provenance import build_run_manifest, canonical_digest
from bsmc_engine.core.provenance_aggregator import aggregate_manifests
from bsmc_engine.core.gradient_adapter import GradientAdapterSpec


FIXTURE_PATH = Path(__file__).parent / "fixtures" / "lean_audit_parity.json"


def load_fixture():
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def make_manifest(fixture, *, exact_mh_or_jitter_zero=None):
    fields = fixture["manifest"]
    approx_flags = dict(fields["approx_flags"])
    if exact_mh_or_jitter_zero is not None:
        approx_flags["exact_mh_or_jitter_zero"] = exact_mh_or_jitter_zero
    return build_run_manifest(
        config=fields["config"],
        seed_root=fields["seed_root"],
        seed_namespace=fields["seed_namespace"],
        mse_kind=fields["mse_kind"],
        n_clipped=fields["n_clipped"],
        invalid_fraction=fields["invalid_fraction"],
        stochastic_warning=fields["stochastic_warning"],
        approx_flags=approx_flags,
        goodhart_caveats=tuple(fields["goodhart_caveats"]),
    )


def reseal_manifest(manifest):
    manifest["content_sha256"] = canonical_digest(
        {key: value for key, value in manifest.items() if key != "content_sha256"}
    )
    return manifest


def test_valid_manifest_and_clean_diagnostics_are_certified():
    fixture = load_fixture()
    diagnostics = quarantine_diagnostics(fixture["clean_diagnostics"])
    assert diagnostics == {
        "n_clipped": 0,
        "invalid_fraction": 0.0,
        "stochastic_warning": False,
        "divergence_count": 0,
    }

    result = aggregate_manifests([make_manifest(fixture)])
    assert len(result.certified) == 1
    assert result.quarantined == ()


def test_zeroed_and_tampered_content_receipts_are_quarantined():
    fixture = load_fixture()
    for receipt in fixture["invalid_receipts"]:
        manifest = make_manifest(fixture)
        manifest["content_sha256"] = receipt["digest"]
        result = aggregate_manifests([manifest])
        assert result.certified == ()
        assert len(result.quarantined) == 1
        assert "content_sha256 mismatch" in result.quarantined[0]["_quarantine_reasons"]


def test_missing_none_and_nonfinite_diagnostics_match_error_contracts():
    fixture = load_fixture()
    for case in fixture["invalid_diagnostics"]:
        diagnostics = dict(fixture["clean_diagnostics"])
        if case["kind"] == "missing":
            diagnostics.pop(case["field"])
        elif case["kind"] == "none":
            diagnostics[case["field"]] = None
        elif case["kind"] == "nan":
            diagnostics[case["field"]] = float("nan")
        elif case["kind"] == "infinity":
            diagnostics[case["field"]] = float("inf")
        else:
            raise AssertionError(f"unknown fixture diagnostic kind: {case['kind']}")

        try:
            quarantine_diagnostics(diagnostics)
        except ValueError as error:
            assert str(error) == case["error"]
        else:
            raise AssertionError(f"{case['name']} unexpectedly passed diagnostic validation")


def test_sampler_class_boundary_mismatch_is_recorded_not_hidden():
    fixture = load_fixture()
    boundary = fixture["sampler_boundary"]
    manifest = make_manifest(
        fixture,
        exact_mh_or_jitter_zero=boundary["python_exact_mh_or_jitter_zero"],
    )
    manifest["sampler_tag"] = boundary["python_sampler_tag"]
    reseal_manifest(manifest)

    result = aggregate_manifests([manifest])
    assert len(result.quarantined) == 1
    assert boundary["python_expected_reason"] in result.quarantined[0]["_quarantine_reasons"]
    assert boundary["python_expected_partition"] == "quarantined"

    spec = GradientAdapterSpec(
        model_spec={"name": "parity-fixture"},
        prior_spec={"family": "normal"},
        data_ref="fixture:lean-audit-parity",
        seed=fixture["manifest"]["seed_root"],
        sampler_class=boundary["python_sampler_tag"],
        mode="hmc_nuts",
    )
    assert spec.sampler_class == boundary["python_sampler_tag"]

    # Lean's auditManifest applies the jitter/coupling condition only to exactMH.
    # For this otherwise-clean hmcNuts fixture, its stated model rule predicts certification.
    assert boundary["lean_sampler_class"] == "hmcNuts"
    assert boundary["lean_receipt"] == "verifiedMatch"
    assert boundary["lean_divergence"] == "presentNat"
    assert boundary["lean_nan_gradient"] == "presentNat"
    assert boundary["lean_inf_gradient"] == "presentNat"
    assert boundary["lean_jitter_zero"] is False
    assert boundary["lean_coupled_shared_key"] is False
    assert boundary["lean_variance_only"] is False
    assert boundary["lean_model_expected_partition"] == "certified"
    assert boundary["python_expected_partition"] != boundary["lean_model_expected_partition"]
