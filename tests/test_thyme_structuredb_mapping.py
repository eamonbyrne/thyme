from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "pipelines"
    / "thyme"
    / "src"
    / "thyme"
    / "utils"
    / "pdb_to_uniprot_variant_matrix.py"
)


def load_module():
    spec = importlib.util.spec_from_file_location("kgf2_pdb_to_uniprot_variant_matrix", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_resolve_uniprot_accession_from_structuredb_uniprot_isoform():
    mod = load_module()
    assert mod.resolve_uniprot_accession_from_structuredb("P06280-2") == "P06280"


def test_resolve_uniprot_accession_from_structuredb_alphafold_id():
    mod = load_module()
    assert mod.resolve_uniprot_accession_from_structuredb("AF-P06280-F1-v4") == "P06280"


def test_get_structure_to_uniprot_residue_map_non_pdb_identity(tmp_path: Path):
    mod = load_module()
    structure_path = tmp_path / "model.pdb"
    structure_path.write_text(
        "\n".join(
            [
                "ATOM      1  CA  ALA A   1      11.000  11.000  11.000  1.00 20.00           C",
                "ATOM      2  CA  GLY A   2      12.000  12.000  12.000  1.00 20.00           C",
                "ATOM      3  CA  SER A   3      13.000  13.000  13.000  1.00 20.00           C",
                "END",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    mapping, chain = mod.get_structure_to_uniprot_residue_map(
        structuredb_id="P06280",
        accession="P06280",
        structure_path=structure_path,
        preferred_chain="A",
    )
    assert chain == "A"
    assert mapping == [(1, 1), (2, 2), (3, 3)]


def test_fetch_build_protein_activity_matrix_uses_structuredb_resolver(tmp_path: Path, monkeypatch):
    mod = load_module()

    monkeypatch.setattr(mod, "resolve_uniprot_accession_from_structuredb", lambda *_args, **_kwargs: "P06280")
    monkeypatch.setattr(mod, "fetch_uniprot_sequence", lambda *_args, **_kwargs: "ACD")
    monkeypatch.setattr(mod, "fetch_alphamissense_records_from_uniprot", lambda *_args, **_kwargs: [{"position": 1}])
    monkeypatch.setattr(
        mod,
        "build_activity_matrix_from_alphamissense",
        lambda seq, records: (np.ones((len(seq), 20), dtype=float), {"sequence": seq, "n_variants_used": 1}),
    )

    matrix, meta = mod.fetch_build_protein_activity_matrix(structuredb_id="AF-P06280-F1", output_dir=str(tmp_path))
    assert matrix is not None
    assert matrix.shape == (3, 20)
    assert meta["uniprot_accession"] == "P06280"


def test_extract_alt_amino_acids_supports_uniprot_alternative_sequence_object():
    mod = load_module()

    feature = {
        "type": "Natural variant",
        "location": {"start": {"value": 3}, "end": {"value": 3}},
        "alternativeSequence": {
            "originalSequence": "L",
            "alternativeSequences": ["P"],
        },
    }

    assert mod._extract_alt_amino_acids(feature) == ["P"]
    assert mod._extract_wild_type_amino_acid(feature) == "L"


def test_extract_alphamissense_records_uses_uniprot_alternative_sequence_object():
    mod = load_module()

    features = [
        {
            "type": "Natural variant",
            "location": {"start": {"value": 47}, "end": {"value": 47}},
            "alternativeSequence": {
                "originalSequence": "W",
                "alternativeSequences": ["R"],
            },
            "predictions": [
                {
                    "sourceType": "AlphaMissense",
                    "score": 0.91,
                }
            ],
        }
    ]

    assert mod._extract_alphamissense_records_from_features(features) == [
        {
            "position": 47,
            "wildType": "W",
            "alt": "R",
            "pathogenicity": 0.91,
        }
    ]


def test_parse_alphafold_substitution_token():
    mod = load_module()

    assert mod._parse_alphafold_substitution_token("W47R") == ("W", 47, "R")
    assert mod._parse_alphafold_substitution_token("bad") is None


def test_fetch_alphamissense_records_from_alphafold(monkeypatch):
    mod = load_module()

    class FakeResponse:
        status_code = 200
        text = "protein_variant,am_pathogenicity,am_class\nW47R,0.9591,LPat\nW47W,0.1,LBen\nbad,0.5,Amb\n"

        def raise_for_status(self):
            return None

    def fake_get(url, headers=None):
        assert url == "https://alphafold.ebi.ac.uk/files/AF-P06280-F1-aa-substitutions.csv"
        return FakeResponse()

    monkeypatch.setattr(mod.requests, "get", fake_get)

    assert mod.fetch_alphamissense_records_from_alphafold("P06280") == [
        {
            "position": 47,
            "wildType": "W",
            "alt": "R",
            "pathogenicity": 0.9591,
        }
    ]


def test_extract_ensembl_transcript_ids_from_uniprot_entry_prefers_mane():
    mod = load_module()

    entry = {
        "uniProtKBCrossReferences": [
            {"database": "Ensembl", "id": "ENST00000600000.2"},
            {"database": "MANE-Select", "id": "ENST00000218516.4"},
            {"database": "Ensembl", "id": "ENST00000600000.2"},
        ]
    }

    assert mod._extract_ensembl_transcript_ids_from_uniprot_entry(entry) == [
        "ENST00000218516",
        "ENST00000600000",
    ]


def test_build_ensembl_hgvs_notations_for_cds():
    mod = load_module()

    assert mod._build_ensembl_hgvs_notations_for_cds("ENST1", "AT") == [
        "ENST1:c.1A>C",
        "ENST1:c.1A>G",
        "ENST1:c.1A>T",
        "ENST1:c.2T>A",
        "ENST1:c.2T>C",
        "ENST1:c.2T>G",
    ]


def test_extract_alphamissense_records_from_ensembl_vep_results():
    mod = load_module()

    results = [
        {
            "input": "ENST00000218516:c.139T>C",
            "transcript_consequences": [
                {
                    "transcript_id": "ENST00000218516",
                    "consequence_terms": ["missense_variant"],
                    "protein_start": 47,
                    "protein_end": 47,
                    "amino_acids": "W/R",
                    "alphamissense": {
                        "am_class": "likely_pathogenic",
                        "am_pathogenicity": 0.9591,
                    },
                }
            ],
        }
    ]

    assert mod._extract_alphamissense_records_from_ensembl_vep_results(
        results,
        "ENST00000218516",
    ) == [
        {
            "position": 47,
            "wildType": "W",
            "alt": "R",
            "pathogenicity": 0.9591,
        }
    ]


def test_fetch_alphamissense_records_from_ensembl(monkeypatch):
    mod = load_module()

    class FakeResponse:
        def __init__(self, *, json_data=None, text=""):
            self._json_data = json_data
            self.text = text

        def raise_for_status(self):
            return None

        def json(self):
            return self._json_data

    entry = {
        "uniProtKBCrossReferences": [
            {"database": "MANE-Select", "id": "ENST00000218516.4"},
        ]
    }

    def fake_get(url, params=None, headers=None):
        assert "sequence/id/ENST00000218516" in url
        assert params == {"type": "cds", "object_type": "transcript", "species": "homo_sapiens"}
        return FakeResponse(text="ATG")

    def fake_post(url, params=None, headers=None, json=None):
        assert url == mod.ENSEMBL_VEP_HGVS_URL
        assert params == {"AlphaMissense": 1}
        assert json == {
            "hgvs_notations": [
                "ENST00000218516:c.1A>C",
                "ENST00000218516:c.1A>G",
                "ENST00000218516:c.1A>T",
                "ENST00000218516:c.2T>A",
                "ENST00000218516:c.2T>C",
                "ENST00000218516:c.2T>G",
                "ENST00000218516:c.3G>A",
                "ENST00000218516:c.3G>C",
                "ENST00000218516:c.3G>T",
            ]
        }
        return FakeResponse(
            json_data=[
                {
                    "input": "ENST00000218516:c.1A>C",
                    "transcript_consequences": [
                        {
                            "transcript_id": "ENST00000218516",
                            "consequence_terms": ["missense_variant"],
                            "protein_start": 1,
                            "protein_end": 1,
                            "amino_acids": "M/L",
                            "alphamissense": {"am_pathogenicity": 0.25},
                        }
                    ],
                }
            ]
        )

    monkeypatch.setattr(mod.requests, "get", fake_get)
    monkeypatch.setattr(mod.requests, "post", fake_post)

    assert mod.fetch_alphamissense_records_from_ensembl("P06280", entry=entry) == [
        {
            "position": 1,
            "wildType": "M",
            "alt": "L",
            "pathogenicity": 0.25,
        }
    ]
