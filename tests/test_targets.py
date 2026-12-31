"""Basic smoke tests for the bluedwarf package."""

from bluedwarf import DEFAULT_TARGETS, TargetClass, __version__


def test_version_defined() -> None:
    assert __version__ == "0.1.0"


def test_default_targets_cover_core_ooco_classes() -> None:
    expected = {"blue-dwarf", "black-dwarf", "dyson-swarm", "kardashev-iii"}
    assert expected.issubset(DEFAULT_TARGETS.keys())
    for slug, target in DEFAULT_TARGETS.items():
        assert isinstance(target, TargetClass)
        assert target.slug == slug
        assert target.name
        assert target.key_signatures
        assert target.primary_surveys
