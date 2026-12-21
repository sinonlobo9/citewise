import pytest

from citewise.feedback.reward import score_report

GOOD = (
    """# EVs and CO2

## Abstract
Electric vehicles reduce lifecycle emissions in most grids [1]. Grid decarbonisation matters [2].

## Table of Contents
1. Findings

## Findings
Battery production adds emissions up front [3], recovered within two years of driving [1, 2].
"""
    + "More analysis. " * 150
    + """

## Key Takeaways
- EVs help [1-3].

## Limitations and Future Work
Projections are uncertain.

## References

1. IEA Global EV Outlook. *iea.org*. <https://www.iea.org/reports/global-ev-outlook-2025>
2. ICCT lifecycle study. *theicct.org*. <https://theicct.org/publication/lifecycle-2021>
3. Nature Sustainability. *nature.com*. <https://www.nature.com/articles/s41893-020-0488-7>
"""
)


def test_good_report_scores_high():
    r = score_report(GOOD, target_sources=3, min_words=200, max_words=800)
    assert r.structure == 1.0 and r.sources == 1.0 and r.diversity == 1.0
    assert r.grounding == 1.0 and r.length == 1.0 and r.total == pytest.approx(1.0)
    assert r.n_references == 3 and r.dangling_citations == 0


def test_hallucinated_citations_are_penalised():
    bad = GOOD.replace("[3], recovered", "[7], recovered")
    r = score_report(bad, target_sources=3, min_words=200, max_words=800)
    assert r.dangling_citations == 1 and r.grounding < 1.0


def test_missing_sections_and_sources():
    r = score_report("Some text without structure.", target_sources=5)
    assert r.structure == 0.0 and r.sources == 0.0 and r.grounding == 0.0
    assert r.total < 0.2


def test_same_domain_lowers_diversity():
    md = GOOD.replace("theicct.org/publication", "www.iea.org/other").replace("nature.com/articles", "iea.org/third")
    assert score_report(md, target_sources=3, min_words=200, max_words=800).diversity == pytest.approx(1 / 3, abs=1e-3)


def test_too_long_is_penalised():
    r = score_report(GOOD, target_sources=3, min_words=50, max_words=100)
    assert r.length < 1.0


def test_human_rating_blends_and_validates():
    r = score_report(GOOD, target_sources=3, min_words=200, max_words=800, human_rating=1)
    assert r.human == 0.0 and r.total == pytest.approx(0.5 * r.automatic)
    with pytest.raises(ValueError):
        score_report(GOOD, human_rating=6)
