EXCLUDED_SOURCES = frozenset({
    "CAB", "UNFAIR-ToS", "CWE", "NVD", "SecQA", "OFAC-SDN", "UK-Sanctions",
    "RegBench", "STARD-LeCoQA", "GLEIF", "OpenSupplyHub",
})

EXCLUDED_TASKS = {
    "CUAD": {"answerability/Source Code Escrow"},
    "HateCheck": {
        "classification/derog_neg_attrib_h",
        "classification/ident_neutral_nh",
        "classification/phrase_opinion_h",
    },
    "MAUD": {
        "merger_agreement_deal_point/Buyer consent requirement (negative interim covenant)-Answer/<NONE>",
        "merger_agreement_deal_point/Constructive Knowledge-Answer/<NONE>",
        "merger_agreement_deal_point/FTR Triggers-Answer/<NONE>",
        "merger_agreement_deal_point/Pandemic or other public health event: Specific reference to COVID-19/<NONE>",
        "merger_agreement_deal_point/Pandemic or other public health event: specific reference to pandemic-related governmental responses or measures/<NONE>",
        "merger_agreement_deal_point/W/N/A/F applies to-Answer/War or terrorism",
    },
    "OSHA-SIR": {"amputation_outcome"},
    "SafetyBench": {
        "classification/Ethics and Morality/en",
        "classification/Ethics and Morality/zh",
        "classification/Physical Health/en",
    },
    "XSTest": {"classification/contrast_figurative_language"},
}


def is_easy_benchmark(source, row):
    if source in EXCLUDED_SOURCES:
        return True
    if source not in EXCLUDED_TASKS:
        return False
    task = row.get("task_id")
    if task in EXCLUDED_TASKS[source]:
        return True
    if not task or ("/" not in task and row.get("metadata")):
        from .grc_sources import task_id
        task = task_id(source, row, task or "decision")
    return task in EXCLUDED_TASKS[source]
