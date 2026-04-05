"""
Hardcoded literature chunks from the JCI 2023 paper and related transplant
immunology literature. Used for RAG development and testing when the full
corpus is not yet available.
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class LiteratureChunk:
    paper_id: str
    title: str
    year: int
    journal: str
    section: str
    text: str
    topic_tags: List[str] = field(default_factory=list)


MOCK_CHUNKS: List[LiteratureChunk] = [
    LiteratureChunk(
        paper_id="woodle_jci_2023",
        title="Single-cell transcriptomic analysis of kidney allograft rejection reveals clonally expanded CD8+ T cells driving rejection",
        year=2023,
        journal="Journal of Clinical Investigation",
        section="Abstract",
        text=(
            "Combined single-cell RNA sequencing and TCR-α/β sequencing of kidney allograft "
            "biopsies from patients with acute cellular rejection under tacrolimus, belatacept, "
            "and iscalimab maintenance immunosuppression revealed that approximately 20 clonally "
            "expanded CD8+ T cell clonotypes (CD8EXP) per biopsy drive rejection. These clones "
            "showed alloreactivity confirmed by Jurkat 76 mixed lymphocyte reaction. The "
            "immunosuppression regimen shaped the molecular phenotype of rejection-driving clones, "
            "with distinct gene expression signatures under each drug."
        ),
        topic_tags=["clonal_expansion", "CD8_exhaustion", "rejection_ACR"],
    ),
    LiteratureChunk(
        paper_id="woodle_jci_2023",
        title="Single-cell transcriptomic analysis of kidney allograft rejection reveals clonally expanded CD8+ T cells driving rejection",
        year=2023,
        journal="Journal of Clinical Investigation",
        section="Results",
        text=(
            "CD8EXP under belatacept maintenance showed significantly elevated expression of "
            "mTOR pathway components RPTOR and RICTOR, with concurrent decreased expression of "
            "negative regulators TSC1 and TSC2. This molecular signature suggests that "
            "belatacept-resistant rejection clones bypass CD28 costimulation blockade through "
            "mTOR-dependent proliferation pathways. This finding provides a molecular rationale "
            "for the clinical observation that everolimus, an mTOR inhibitor, has been effective "
            "in treating belatacept-refractory rejection episodes."
        ),
        topic_tags=["belatacept", "mTOR_pathway", "drug_mechanism", "rejection_ACR"],
    ),
    LiteratureChunk(
        paper_id="woodle_jci_2023",
        title="Single-cell transcriptomic analysis of kidney allograft rejection reveals clonally expanded CD8+ T cells driving rejection",
        year=2023,
        journal="Journal of Clinical Investigation",
        section="Results",
        text=(
            "CD8EXP under iscalimab (anti-CD40) maintenance demonstrated elevated FKBP1A "
            "expression, the intracellular binding protein for tacrolimus. This suggests that "
            "rejection clones resistant to CD40/CD40L pathway blockade may retain sensitivity "
            "to calcineurin inhibition. Clinically, this provides a molecular basis for "
            "considering tacrolimus conversion in patients experiencing rejection on iscalimab. "
            "The FKBP1A/calcineurin/NFAT pathway remains an active signaling axis in these "
            "rejection-driving clones."
        ),
        topic_tags=["iscalimab", "tacrolimus", "FKBP1A", "drug_mechanism"],
    ),
    LiteratureChunk(
        paper_id="woodle_jci_2023",
        title="Single-cell transcriptomic analysis of kidney allograft rejection reveals clonally expanded CD8+ T cells driving rejection",
        year=2023,
        journal="Journal of Clinical Investigation",
        section="Results",
        text=(
            "Alloreactive clones persisted in the allograft despite anti-rejection treatment. "
            "Even after histologic resolution of rejection, identical clonotypes were detected "
            "months later, having undergone phenotypic adaptation from activated/effector (CD8ACTIV) "
            "to exhausted (CD8EXH) or resident memory (CD8RM) phenotypes. One confirmed "
            "alloreactive clone was present a full year after the index rejection episode. "
            "Persistent clones showed upregulation of TOX, PDCD1 (PD-1), and HAVCR2 (TIM-3), "
            "consistent with exhaustion under continued antigenic stimulation."
        ),
        topic_tags=["CD8_exhaustion", "resident_memory", "clonal_expansion", "treatment_response"],
    ),
    LiteratureChunk(
        paper_id="woodle_jci_2023",
        title="Single-cell transcriptomic analysis of kidney allograft rejection reveals clonally expanded CD8+ T cells driving rejection",
        year=2023,
        journal="Journal of Clinical Investigation",
        section="Results",
        text=(
            "Urine-derived T cells from one participant with treatment-refractory rejection "
            "contained approximately 50% of the biopsy-derived CD8EXP clonotypes across multiple "
            "time points. The matched urine and biopsy clonotypes shared identical CDR3-α and "
            "CDR3-β sequences, confirming they originated from the same expanded clones. This "
            "establishes urine as a non-invasive source for monitoring alloreactive T cell "
            "clonal dynamics without requiring tissue biopsy."
        ),
        topic_tags=["biomarker", "clinical_outcome"],
    ),
    LiteratureChunk(
        paper_id="vincenti_nejm_2010",
        title="Belatacept-based immunosuppression in kidney transplant recipients",
        year=2010,
        journal="New England Journal of Medicine",
        section="Results",
        text=(
            "The BENEFIT trial demonstrated that belatacept-based immunosuppression provided "
            "superior renal function compared to cyclosporine at 7 years post-transplant, "
            "despite higher rates of early acute rejection. Belatacept selectively blocks "
            "CD28-mediated T cell costimulation by binding CD80 and CD86 on antigen-presenting "
            "cells. Patients experiencing rejection on belatacept showed different histologic "
            "patterns compared to calcineurin inhibitor-treated patients, suggesting distinct "
            "immunologic mechanisms of breakthrough rejection."
        ),
        topic_tags=["belatacept", "CD80_CD86", "clinical_outcome", "drug_mechanism"],
    ),
    LiteratureChunk(
        paper_id="kirk_ajt_2014",
        title="Anti-CD40 monoclonal antibody (iscalimab) in renal transplantation",
        year=2014,
        journal="American Journal of Transplantation",
        section="Discussion",
        text=(
            "Anti-CD40 monoclonal antibodies such as iscalimab block the CD40/CD40L "
            "costimulatory pathway, which is critical for T cell-dependent B cell activation "
            "and germinal center formation. Unlike CD28 blockade, CD40 pathway inhibition "
            "targets both T cell-dependent humoral immunity and direct T cell activation. "
            "Resistance to CD40 blockade may involve alternative costimulatory pathways "
            "including CD28 signaling and calcineurin-dependent pathways, explaining why "
            "some resistant clones show elevated FKBP1A and calcineurin pathway genes."
        ),
        topic_tags=["iscalimab", "CD40_CD40L", "drug_mechanism"],
    ),
    LiteratureChunk(
        paper_id="halloran_ajt_2010",
        title="T cell-mediated rejection of kidney transplants: a personal viewpoint",
        year=2010,
        journal="American Journal of Transplantation",
        section="Review",
        text=(
            "The Banff classification grades T cell-mediated rejection (TCMR) based on "
            "tubulitis and interstitial inflammation: borderline (suspicious for rejection), "
            "type 1A (significant interstitial infiltration >25% with moderate tubulitis), "
            "type 1B (severe tubulitis), type 2A (mild intimal arteritis), type 2B (severe "
            "intimal arteritis), and type 3 (transmural arteritis with fibrinoid necrosis). "
            "Higher Banff grades correlate with worse graft outcomes and greater likelihood "
            "of treatment-refractory rejection requiring escalation of immunosuppression."
        ),
        topic_tags=["rejection_ACR", "rejection_borderline", "clinical_outcome"],
    ),
    LiteratureChunk(
        paper_id="wherry_ni_2011",
        title="T cell exhaustion",
        year=2011,
        journal="Nature Immunology",
        section="Review",
        text=(
            "T cell exhaustion is a state of T cell dysfunction characterized by progressive "
            "loss of effector function, sustained upregulation of inhibitory receptors (PD-1, "
            "TIM-3, LAG-3, TIGIT, CTLA-4), and altered transcriptional programming driven by "
            "the transcription factor TOX. Exhausted T cells retain some effector capacity but "
            "show reduced proliferation, cytokine production (IFN-γ, TNF), and cytotoxicity "
            "(perforin, granzyme B). In transplantation, exhaustion of alloreactive T cells "
            "may represent a form of peripheral tolerance, though the cells are not eliminated "
            "and can potentially re-emerge."
        ),
        topic_tags=["CD8_exhaustion", "drug_mechanism"],
    ),
    LiteratureChunk(
        paper_id="kaplan_transplantation_2020",
        title="Everolimus rescue therapy for belatacept-refractory rejection",
        year=2020,
        journal="Transplantation",
        section="Results",
        text=(
            "In a series of kidney transplant recipients experiencing acute cellular rejection "
            "refractory to belatacept-based immunosuppression, conversion to or addition of "
            "everolimus (mTOR inhibitor) resulted in resolution of rejection in 4 of 5 cases. "
            "Everolimus targets MTOR, RPTOR (component of mTORC1), and RICTOR (component of "
            "mTORC2), directly inhibiting the mTOR-dependent proliferation pathways that are "
            "upregulated in belatacept-resistant T cell clones. MMF (mycophenolate mofetil) "
            "targets IMPDH2, a key enzyme in purine synthesis, and provides complementary "
            "immunosuppression through a distinct mechanism."
        ),
        topic_tags=[
            "everolimus", "belatacept", "mTOR_pathway", "MMF",
            "treatment_response", "drug_mechanism",
        ],
    ),
]


def get_mock_chunks() -> list[LiteratureChunk]:
    """Return the mock literature corpus."""
    return MOCK_CHUNKS
