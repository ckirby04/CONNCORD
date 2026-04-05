"""
RAG engine for immunosuppression recommendation report generation.
Orchestrates: gene signature → query → retrieval → Claude API → ISReport.
"""

import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import load_dotenv

load_dotenv()

from apps.app4_rag.build_corpus import build_corpus_from_mock
from apps.app4_rag.extract_signature import GENE_PANELS, extract_cd8exp_signature, signature_to_text
from apps.app4_rag.index_corpus import CorpusIndex
from apps.app4_rag.schemas import ISReport
from tests.fixtures.mock_literature import LiteratureChunk

SYSTEM_PROMPT = """You are a precision transplant immunology clinical decision support system.
You generate evidence-based immunosuppression adjustment recommendations grounded in published literature.

Your reports must:
1. Identify which drug targets are expressed by the patient's CD8EXP clones
2. Flag resistance or sensitivity markers for each IS drug
3. Recommend specific IS adjustments with cited supporting evidence
4. Flag any gene expression patterns associated with treatment-refractory rejection
5. Compare the patient's molecular profile to published cohorts where relevant

Format all output as a single JSON object matching this exact schema:
{
  "patient_id": "string",
  "is_regimen_current": "string",
  "cd8exp_dominant_phenotype": "activated" | "exhausted" | "resident_memory" | "mixed",
  "drug_assessments": [
    {
      "drug": "string",
      "current_regimen": true/false,
      "sensitivity_markers_present": ["gene1", "gene2"],
      "resistance_markers_present": ["gene1"],
      "recommendation": "continue" | "switch_to" | "add" | "reduce" | "avoid",
      "evidence_citations": ["Paper Title (Year)"],
      "confidence": "high" | "moderate" | "low"
    }
  ],
  "primary_recommendation": "string - one sentence summary",
  "risk_flags": [
    {
      "flag": "string description",
      "supporting_genes": ["gene1"],
      "clinical_implication": "string"
    }
  ],
  "comparator_cohorts": ["string descriptions"],
  "confidence_overall": "high" | "moderate" | "low",
  "limitations": "string"
}

Cite specific papers by title and year. Never make recommendations without grounding in retrieved evidence.
Always acknowledge uncertainty when evidence is limited.
Return ONLY the JSON object, no additional text."""


class RAGEngine:
    """
    Retrieval-Augmented Generation engine for immunosuppression recommendations.
    """

    def __init__(
        self,
        drug_map_path: Optional[Path] = None,
        index_dir: Optional[Path] = None,
        use_mock: bool = True,
        anthropic_api_key: Optional[str] = None,
    ):
        self.use_mock = use_mock

        # Load drug-gene mapping
        if drug_map_path is None:
            drug_map_path = Path("data/drug_targets/drug_gene_map.json")
        self.drug_gene_map = json.loads(drug_map_path.read_text(encoding="utf-8"))

        # Initialize index
        self.index = CorpusIndex()
        if use_mock:
            chunks = build_corpus_from_mock()
            self.index.build(chunks, use_tfidf_fallback=True)
        elif index_dir is not None:
            self.index.load(index_dir)

        # Anthropic client (lazy init)
        self._client = None
        self._api_key = anthropic_api_key or os.environ.get("ANTHROPIC_API_KEY")

    @property
    def client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic(api_key=self._api_key)
        return self._client

    def generate_report(self, signature: Dict, top_k: int = 8) -> ISReport:
        """
        Generate an IS recommendation report from a patient's gene signature.

        Parameters
        ----------
        signature : dict
            Output of extract_cd8exp_signature().
        top_k : int
            Number of literature chunks to retrieve.

        Returns
        -------
        ISReport
        """
        # Build query and retrieve
        query_text = self.build_query_text(signature)
        retrieved = self.index.search(query_text, top_k=top_k)

        # Build context from retrieved chunks
        context = self._format_retrieved_context(retrieved)

        # Call Claude API
        user_message = self._build_user_message(signature, context)
        response_text = self._call_claude(user_message)

        # Parse response into ISReport
        report = self._parse_report(response_text, signature)
        return report

    def generate_report_from_adata(self, adata, patient_id: str, top_k: int = 8) -> ISReport:
        """
        End-to-end: AnnData → signature extraction → RAG → ISReport.
        """
        signature = extract_cd8exp_signature(adata, patient_id)
        return self.generate_report(signature, top_k=top_k)

    def build_query_text(self, signature: Dict) -> str:
        """Convert gene signature to a natural language query for retrieval."""
        return signature_to_text(signature)

    def _format_retrieved_context(self, retrieved: list) -> str:
        """Format retrieved chunks into a context string."""
        parts = []
        for chunk, score in retrieved:
            parts.append(
                f"[{chunk.title} ({chunk.year}), {chunk.journal}, {chunk.section}]\n{chunk.text}"
            )
        return "\n\n---\n\n".join(parts)

    def _build_user_message(self, signature: Dict, context: str) -> str:
        """Build the user message for the Claude API call."""
        # Clean signature for JSON serialization (remove non-serializable items)
        clean_sig = {}
        for k, v in signature.items():
            if isinstance(v, (dict, str, int, float, bool, list)):
                clean_sig[k] = v

        return f"""Patient Molecular Profile:
{json.dumps(clean_sig, indent=2)}

Drug-Target Mapping Reference:
{json.dumps(self.drug_gene_map, indent=2)}

Retrieved Literature:
{context}

Generate a structured immunosuppression recommendation report for this patient."""

    def _call_claude(self, user_message: str, max_retries: int = 2) -> str:
        """Call Claude API with retry logic."""
        last_error = None

        for attempt in range(max_retries + 1):
            try:
                response = self.client.messages.create(
                    model="claude-sonnet-4-20250514",
                    max_tokens=2000,
                    system=SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": user_message}],
                )
                return response.content[0].text
            except Exception as e:
                last_error = e
                if attempt < max_retries:
                    continue

        raise RuntimeError(f"Claude API failed after {max_retries + 1} attempts: {last_error}")

    def _parse_report(self, response_text: str, signature: Dict) -> ISReport:
        """Parse Claude's response into an ISReport, with fallback extraction."""
        patient_id = signature.get("patient_id", "unknown")

        # Try direct JSON parse
        try:
            data = json.loads(response_text)
            data["patient_id"] = patient_id
            return ISReport(**data)
        except (json.JSONDecodeError, Exception):
            pass

        # Try extracting JSON from markdown code block
        json_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", response_text, re.DOTALL)
        if json_match:
            try:
                data = json.loads(json_match.group(1))
                data["patient_id"] = patient_id
                return ISReport(**data)
            except (json.JSONDecodeError, Exception):
                pass

        # Try finding JSON object in response
        brace_match = re.search(r"\{.*\}", response_text, re.DOTALL)
        if brace_match:
            try:
                data = json.loads(brace_match.group(0))
                data["patient_id"] = patient_id
                return ISReport(**data)
            except (json.JSONDecodeError, Exception):
                pass

        # Last resort: return a minimal report with the raw response
        return ISReport(
            patient_id=patient_id,
            is_regimen_current=signature.get("is_regimen", "unknown"),
            cd8exp_dominant_phenotype="mixed",
            drug_assessments=[],
            primary_recommendation=f"Report generation produced non-structured output. Raw response available for expert review.",
            risk_flags=[],
            comparator_cohorts=[],
            confidence_overall="low",
            limitations=f"Failed to parse structured report. Raw response: {response_text[:500]}",
        )
