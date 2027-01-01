import pytest

from bsmc_engine.core.provenance import build_run_manifest, canonical_digest
from bsmc_engine.core.provenance_aggregator import (
    AggregationPolicy,
    aggregate_manifests,
)


def certified_manifest(**overrides):
    manifest = build_run_manifest(
        config={"seed": 12345, "draws": 100},
        seed_root=12345,
        seed_namespace="bsmc-v1:sampler",
        mse_kind="variance_plus_bias_squared",
        n_clipped=0,
        invalid_fraction=0.0,
        stochastic_warning=False,
        approx_flags={
            "approx_crn_comparison": False,
            "exact_mh_or_jitter_zero": True,
        },
    )
    manifest.update(overrides)
    manifest["content_sha256"] = canonical_digest(
        {key: value for key, value in manifest.items() if key != "content_sha256"}
    )
    return manifest


def test_certified_and_quarantined_partition():
    certified = certified_manifest()
    quarantined = certified_manifest(
        mse_kind="variance_only",
        n_clipped=2,
        invalid_fraction=0.25,
    )
    result = aggregate_manifests([certified, quarantined])
    assert len(result.certified) == 1
    assert len(result.quarantined) == 1
    assert "variance_only MSE is uncertified" in result.quarantined[0]["_quarantine_reasons"]


@pytest.mark.parametrize("missing_field", [
    "config_sha256",
    "seed_sequence_root",
    "seed_namespace",
    "mse_kind",
    "n_clipped",
    "invalid_fraction",
    "stochastic_warning",
    "approx_flags",
    "goodhart_caveats",
    "cryptographic_signature",
    "content_sha256",
])
def test_missing_required_field_is_quarantined(missing_field):
    manifest = certified_manifest()
    del manifest[missing_field]
    result = aggregate_manifests([manifest])
    assert result.certified == ()
    assert len(result.quarantined) == 1


def test_malformed_manifests_are_quarantined():
    result = aggregate_manifests([None, {"seed_namespace": 123}])
    assert len(result.quarantined) == 2
    assert result.certified == ()


def test_override_requires_explicit_disclosure():
    manifest = certified_manifest(n_clipped=1)
    blocked = aggregate_manifests([manifest])
    assert blocked.pooled_override == ()

    allowed = aggregate_manifests(
        [manifest],
        AggregationPolicy(
            allow_uncertified_override=True,
            override_disclosure="POOLING OVERRIDE: clipping disclosed",
        ),
    )
    assert len(allowed.pooled_override) == 1
    assert allowed.pooled_override[0]["n_clipped"] == 1
    assert allowed.pooling_disclosure


@pytest.mark.parametrize("digest", ["0" * 64, "f" * 64])
def test_zeroed_or_tampered_content_digest_is_quarantined(digest):
    manifest = certified_manifest()
    manifest["content_sha256"] = digest
    result = aggregate_manifests([manifest])
    assert result.certified == ()
    assert len(result.quarantined) == 1
    assert "content_sha256 mismatch" in result.quarantined[0]["_quarantine_reasons"]


def test_content_digest_covers_extra_payload_fields():
    manifest = certified_manifest()
    manifest["sampler_tag"] = "hmc_nuts"
    result = aggregate_manifests([manifest])
    assert result.certified == ()
    assert "content_sha256 mismatch" in result.quarantined[0]["_quarantine_reasons"]


def test_schema_and_mathematical_spec_mismatches_are_quarantined():
    manifest = certified_manifest()
    manifest["schema_version"] = 2
    manifest["mathematical_spec"] = {"shape": [2], "dtype": "float64"}
    manifest["mathematical_spec_sha256"] = "a" * 64
    manifest["content_sha256"] = canonical_digest(
        {key: value for key, value in manifest.items() if key != "content_sha256"}
    )
    result = aggregate_manifests([manifest])
    assert result.certified == ()
    reasons = result.quarantined[0]["_quarantine_reasons"]
    assert "unsupported or malformed schema_version" in reasons
    assert "mathematical_spec_sha256 mismatch" in reasons


def test_matching_schema_and_mathematical_spec_are_certifiable():
    spec = {"shape": [2], "dtype": "float64"}
    manifest = certified_manifest()
    manifest["schema_version"] = 1
    manifest["mathematical_spec"] = spec
    manifest["mathematical_spec_sha256"] = canonical_digest(spec)
    manifest["content_sha256"] = canonical_digest(
        {key: value for key, value in manifest.items() if key != "content_sha256"}
    )
    result = aggregate_manifests([manifest])
    assert len(result.certified) == 1
    assert result.quarantined == ()


def test_python_policy_requires_zero_jitter_flag_for_hmc_nuts_too():
    manifest = certified_manifest()
    manifest["sampler_tag"] = "hmc_nuts"
    manifest["approx_flags"]["exact_mh_or_jitter_zero"] = False
    manifest["content_sha256"] = canonical_digest(
        {key: value for key, value in manifest.items() if key != "content_sha256"}
    )

    result = aggregate_manifests([manifest])
    assert result.certified == ()
    assert len(result.quarantined) == 1
    assert "zero-jitter exact MH not certified" in result.quarantined[0]["_quarantine_reasons"]
