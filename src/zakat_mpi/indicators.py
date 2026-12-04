"""The 20 deprivation indicators of the MPI survey, grouped by domain.

`BLB` (urban/rural stratum) and the household ID `R` are survey variables,
not deprivation indicators, so they are not listed here.
"""

from collections import Counter
from typing import Dict, List, Mapping, Sequence, Tuple

# Domain -> [(SPSS variable, short label)], in display order.
INDICATOR_GROUPS: Dict[str, List[Tuple[str, str]]] = {
    "Economic": [
        ("PendapatanbulananpurataisirumahkurangdaripadaPGK", "Income below PGK"),
        ("Isirumahtidakmampumenyewadanmemilikirumah", "Cannot afford to rent or own a home"),
    ],
    "Living standards": [
        ("Keadaantempattinggalusangataumulaiburuk", "Dilapidated housing"),
        ("Lebih2ahliisirumahbilik", "More than 2 people per room"),
        ("Menggunakantandasselaindaripadatandaspam", "No flush toilet"),
        ("TiadakemudahanKutipanSampah", "No waste collection"),
        ("Semuaahliisirumahsamaadatidakmenggunakanpengangkutanpersendirian", "No private transport"),
    ],
    "Digital": [
        ("Tidakmemilikitelefontaliantetapatautelefonbimbit", "No phone"),
        ("Tidakdapatmengaksesinternet", "No internet access"),
        ("TidakmendapatkemudahanawamTeknologiICT", "No public ICT facilities"),
    ],
    "Education": [
        ("Semuaahliisirumahberumur1760tahunmempunyaikurangdaripada11tahunp", "All adults 17-60 under 11 years' schooling"),
        ("Kanakkanakantara616tahunyangtidakbersekolah", "Child aged 6-16 not in school"),
    ],
    "Maqasid Syariah": [
        ("Pemeliharaanagama", "Religion (agama)"),
        ("Pemeliharaanakal", "Intellect (akal)"),
        ("Pemeliharaannyawa", "Life (nyawa)"),
        ("Pemeliharaanketurunan", "Lineage (keturunan)"),
        ("Pemeliharaanharta", "Wealth (harta)"),
    ],
    "Food and health": [
        ("Pengambilanmakanankurangdaripadatiga3kalisehari", "Fewer than 3 meals a day"),
        ("Selaindaripadabekalanairterawatdidalamrumahdanpaipairawampaipber", "No treated piped water"),
        ("IndikatorKemudahanJarakkepadakemudahankesihatanmelebihi3kmdantia", "Health facility over 3 km away"),
    ],
}

LABELS: Dict[str, str] = {col: label for items in INDICATOR_GROUPS.values() for col, label in items}
DOMAIN_OF: Dict[str, str] = {col: domain for domain, items in INDICATOR_GROUPS.items() for col, _ in items}
MAQASID = [col for col, _ in INDICATOR_GROUPS["Maqasid Syariah"]]

# Short nouns for naming classes, and the domains that count as material (income, housing, goods, services).
DOMAIN_NOUNS = {"Economic": "economic", "Living standards": "housing", "Digital": "digital",
                "Education": "education", "Maqasid Syariah": "Maqasid", "Food and health": "food and health"}
MATERIAL_DOMAINS = ("Economic", "Living standards", "Digital", "Food and health")

# Zakat assistance suggested when a cluster is deprived well above the sample rate on an
# indicator in this domain (see zakat_mpi.profiling.flag_elevated).
INTERVENTIONS_BY_DOMAIN = {
    "Economic": "Cash assistance (wang zakat) for fakir and miskin households",
    "Living standards": "Housing assistance and utilities support",
    "Digital": "ICT training and device provision",
    "Education": "Education aid (bantuan pendidikan) and vocational training",
}
INTERVENTIONS_BY_MAQASID = {
    "Pemeliharaannyawa": "Immediate cash and medical aid",
    "Pemeliharaanharta": "Immediate cash and medical aid",
    "Pemeliharaanakal": "Education aid (bantuan pendidikan) or vocational training",
    "Pemeliharaanketurunan": "Education aid (bantuan pendidikan) or vocational training",
}
NO_ELEVATED_RISK = "Preventive support and monitoring"


def indicator_columns(columns: Sequence[str]) -> List[str]:
    """Indicators present in `columns`, in display order."""
    present = set(columns)
    return [col for items in INDICATOR_GROUPS.values() for col, _ in items if col in present]


def label(col: str) -> str:
    """Short display label for a survey variable."""
    return LABELS.get(col, col)


def _join(words: Sequence[str]) -> str:
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def _sentence_case(text: str) -> str:
    return text[0].upper() + text[1:]


def name_class(share: Mapping[str, float], relative_risk: Mapping[str, float], elevated: Mapping[str, bool],
               common_share: float = 0.5) -> str:
    """Short name for one class from the domains where its deprivations stand out.

    share, relative_risk and elevated are keyed by indicator: the share of the class deprived,
    that share over the sample rate, and whether the relative risk counts as elevated.

    - Elevated indicators: named after their one or two most frequent domains,
      e.g. "Maqasid and digital deprivation".
    - Otherwise, when the indicators at least half the class is deprived on are all material and
      the class is below the sample rate on every Maqasid indicator: "Material deprivation only".
    - Otherwise the domains of those common indicators, or "Few deprivations" if there are none.
    """
    high = [col for col, flag in elevated.items() if flag]
    if high:
        domains = [d for d, _ in Counter(DOMAIN_OF.get(col, "Other") for col in high).most_common(2)]
        return _sentence_case(_join([DOMAIN_NOUNS.get(d, d.lower()) for d in domains]) + " deprivation")
    common = [col for col, value in share.items() if value >= common_share]
    if not common:
        return "Few deprivations"
    below_on_maqasid = all(relative_risk[col] < 1 for col in MAQASID if col in relative_risk)
    if below_on_maqasid and all(DOMAIN_OF.get(col) in MATERIAL_DOMAINS for col in common):
        return "Material deprivation only"
    domains = list(dict.fromkeys(DOMAIN_OF.get(col, "Other") for col in common))[:2]
    return _sentence_case(_join([DOMAIN_NOUNS.get(d, d.lower()) for d in domains]) + " deprivation")


def suggest_interventions(high_risk_cols: Sequence[str]) -> List[str]:
    """Zakat interventions matching a cluster's high-risk indicators, without duplicates."""
    suggestions: List[str] = []
    for col in high_risk_cols:
        text = INTERVENTIONS_BY_MAQASID.get(col) or INTERVENTIONS_BY_DOMAIN.get(DOMAIN_OF.get(col, ""))
        if text and text not in suggestions:
            suggestions.append(text)
    return suggestions or [NO_ELEVATED_RISK]
