from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np
import pytest

from fauna_rag_scraper.indexing.builder import IndexBuildError, build_index, validate_faiss_index
from fauna_rag_scraper.indexing.cache import IndexInputPaths
from pdf_fixtures import embedded_chunks_payload, indexing_input, text_chunks_payload


def _local_input(
    tmp_path: Path,
    *,
    vectors: tuple[tuple[float, ...], ...],
    document_id: str = "fonte-0123456789abcdef",
) -> tuple:
    tmp_path.mkdir(parents=True, exist_ok=True)
    _download, _chunking, manifest, chunks, embedded = indexing_input(
        document_id=document_id,
        texts=tuple(f"chunk {index}" for index in range(len(vectors))),
        vectors=vectors,
    )
    chunks_path = tmp_path / "source-chunks.jsonl"
    embeddings_path = tmp_path / "source-embeddings.jsonl"
    chunks_path.write_bytes(text_chunks_payload(chunks))
    embeddings_path.write_bytes(embedded_chunks_payload(embedded))
    return manifest, IndexInputPaths(chunks_path, embeddings_path, 0)


def test_builds_exact_cosine_index_and_aligned_artifacts(tmp_path: Path) -> None:
    manifest, paths = _local_input(
        tmp_path,
        vectors=((2.0, 0.0, 0.0), (0.0, 3.0, 0.0), (1.0, 1.0, 0.0)),
    )

    built = build_index(
        documents=((manifest, paths),),
        output_directory=tmp_path / "build",
        dimensions=3,
        batch_size=2,
    )

    validate_faiss_index(built.index.path, dimensions=3, chunk_count=3)
    index = faiss.read_index(str(built.index.path))
    query = np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32)
    scores, positions = index.search(query, 3)
    vector_map = [json.loads(line) for line in built.vector_map.path.read_text().splitlines()]
    chunks = [json.loads(line) for line in built.chunks.path.read_text().splitlines()]

    assert int(index.ntotal) == 3
    assert positions[0].tolist() == [0, 2, 1]
    assert scores[0][0] == pytest.approx(1.0)
    assert [item["vector_index"] for item in vector_map] == [0, 1, 2]
    assert [item["chunk_id"] for item in vector_map] == [item["chunk_id"] for item in chunks]


def test_rejects_zero_vector_and_misaligned_embedding(tmp_path: Path) -> None:
    manifest, paths = _local_input(tmp_path, vectors=((0.0, 0.0, 0.0),))
    with pytest.raises(IndexBuildError, match="norma zero"):
        build_index(
            documents=((manifest, paths),),
            output_directory=tmp_path / "zero",
            dimensions=3,
            batch_size=1,
        )

    manifest, paths = _local_input(tmp_path / "other", vectors=((1.0, 0.0, 0.0),))
    payload = json.loads(paths.embeddings.read_text().strip())
    payload["text_sha256"] = "f" * 64
    paths.embeddings.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    with pytest.raises(IndexBuildError, match="não corresponde"):
        build_index(
            documents=((manifest, paths),),
            output_directory=tmp_path / "misaligned",
            dimensions=3,
            batch_size=1,
        )


def test_rejects_corrupt_serialized_index(tmp_path: Path) -> None:
    path = tmp_path / "knowledge.index"
    path.write_bytes(b"not-faiss")
    with pytest.raises(IndexBuildError, match="reconstruído"):
        validate_faiss_index(path, dimensions=3, chunk_count=1)


@pytest.mark.parametrize(
    ("dimensions", "batch_size"),
    [(0, 1), (-1, 1), (3, 0), (3, -1)],
)
def test_rejects_invalid_build_parameters(
    tmp_path: Path,
    dimensions: int,
    batch_size: int,
) -> None:
    manifest, paths = _local_input(tmp_path, vectors=((1.0, 0.0, 0.0),))

    with pytest.raises(IndexBuildError, match="inválido"):
        build_index(
            documents=((manifest, paths),),
            output_directory=tmp_path / "build",
            dimensions=dimensions,
            batch_size=batch_size,
        )


def test_rejects_empty_document_collection(tmp_path: Path) -> None:
    with pytest.raises(IndexBuildError, match="não há documentos"):
        build_index(
            documents=(),
            output_directory=tmp_path / "build",
            dimensions=3,
            batch_size=1,
        )


def test_batch_size_does_not_change_any_published_content(tmp_path: Path) -> None:
    vectors = tuple((float(index + 1), 2.0, 3.0) for index in range(7))
    manifest, paths = _local_input(tmp_path / "input", vectors=vectors)

    single = build_index(
        documents=((manifest, paths),),
        output_directory=tmp_path / "single",
        dimensions=3,
        batch_size=1,
    )
    batched = build_index(
        documents=((manifest, paths),),
        output_directory=tmp_path / "batched",
        dimensions=3,
        batch_size=5,
    )

    for first, second in (
        (single.index, batched.index),
        (single.chunks, batched.chunks),
        (single.vector_map, batched.vector_map),
    ):
        assert first.sha256 == second.sha256
        assert first.content_length == second.content_length
        assert first.path.read_bytes() == second.path.read_bytes()


def test_multiple_documents_keep_global_vector_alignment(tmp_path: Path) -> None:
    first = _local_input(
        tmp_path / "first",
        vectors=((4.0, 0.0, 0.0), (0.0, 5.0, 0.0)),
        document_id="fonte-aaaaaaaaaaaaaaaa",
    )
    second = _local_input(
        tmp_path / "second",
        vectors=((0.0, 0.0, 6.0),),
        document_id="fonte-bbbbbbbbbbbbbbbb",
    )

    built = build_index(
        documents=(first, second),
        output_directory=tmp_path / "build",
        dimensions=3,
        batch_size=2,
    )
    chunks = [json.loads(line) for line in built.chunks.path.read_text().splitlines()]
    vector_map = [json.loads(line) for line in built.vector_map.path.read_text().splitlines()]
    index = faiss.read_index(str(built.index.path))

    assert built.chunk_count == 3
    assert [item["document_id"] for item in chunks] == [
        "fonte-aaaaaaaaaaaaaaaa",
        "fonte-aaaaaaaaaaaaaaaa",
        "fonte-bbbbbbbbbbbbbbbb",
    ]
    assert [item["vector_index"] for item in vector_map] == [0, 1, 2]
    for position, mapping in enumerate(vector_map):
        assert mapping["chunk_id"] == chunks[position]["chunk_id"]
        assert np.linalg.norm(index.reconstruct(position)) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("target", "payload", "message"),
    [
        ("chunks", b"\n", "linha vazia"),
        ("embeddings", b"\n", "linha vazia"),
        ("chunks", b"{\n", "registro inválido"),
        ("embeddings", b"{\n", "registro inválido"),
        ("chunks", b"\xff\n", "UTF-8"),
        ("embeddings", b"\xff\n", "UTF-8"),
    ],
)
def test_rejects_corrupt_jsonl_inputs(
    tmp_path: Path,
    target: str,
    payload: bytes,
    message: str,
) -> None:
    manifest, paths = _local_input(tmp_path, vectors=((1.0, 0.0, 0.0),))
    getattr(paths, target).write_bytes(payload)

    with pytest.raises(IndexBuildError, match=message):
        build_index(
            documents=((manifest, paths),),
            output_directory=tmp_path / "build",
            dimensions=3,
            batch_size=1,
        )


@pytest.mark.parametrize("missing_target", ["chunks", "embeddings"])
def test_rejects_missing_input_files(tmp_path: Path, missing_target: str) -> None:
    manifest, paths = _local_input(tmp_path, vectors=((1.0, 0.0, 0.0),))
    getattr(paths, missing_target).unlink()

    with pytest.raises(IndexBuildError, match="abrir"):
        build_index(
            documents=((manifest, paths),),
            output_directory=tmp_path / "build",
            dimensions=3,
            batch_size=1,
        )


@pytest.mark.parametrize("extra_target", ["chunks", "embeddings"])
def test_rejects_different_jsonl_line_counts(tmp_path: Path, extra_target: str) -> None:
    manifest, paths = _local_input(tmp_path, vectors=((1.0, 0.0, 0.0),))
    path = getattr(paths, extra_target)
    path.write_bytes(path.read_bytes() + path.read_bytes())

    with pytest.raises(IndexBuildError, match="quantidades diferentes"):
        build_index(
            documents=((manifest, paths),),
            output_directory=tmp_path / "build",
            dimensions=3,
            batch_size=1,
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("chunk_id", "outro-chunk-valido"),
        ("chunk_index", 1),
        ("document_id", "fonte-outro"),
        ("document_sha256", "f" * 64),
        ("text_sha256", "f" * 64),
        ("extraction_version", "v2"),
        ("chunking_version", "v2"),
        ("embedding_version", "v2"),
        ("embedding_model", "outro-modelo"),
    ],
)
def test_rejects_every_embedding_chunk_identity_mismatch(
    tmp_path: Path,
    field: str,
    value: object,
) -> None:
    manifest, paths = _local_input(tmp_path, vectors=((1.0, 0.0, 0.0),))
    record = json.loads(paths.embeddings.read_text())
    record[field] = value
    paths.embeddings.write_text(json.dumps(record) + "\n", encoding="utf-8")

    with pytest.raises(IndexBuildError, match="não corresponde"):
        build_index(
            documents=((manifest, paths),),
            output_directory=tmp_path / "build",
            dimensions=3,
            batch_size=1,
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("chunk_index", 1, "outro documento"),
        ("document_id", "fonte-outro", "outro documento"),
        ("document_sha256", "f" * 64, "outro documento"),
        ("extraction_version", "v2", "outro documento"),
        ("chunking_version", "v2", "outro documento"),
        ("text_sha256", "f" * 64, "text_sha256"),
    ],
)
def test_rejects_every_source_chunk_identity_mismatch(
    tmp_path: Path,
    field: str,
    value: object,
    message: str,
) -> None:
    manifest, paths = _local_input(tmp_path, vectors=((1.0, 0.0, 0.0),))
    record = json.loads(paths.chunks.read_text())
    record[field] = value
    paths.chunks.write_text(json.dumps(record) + "\n", encoding="utf-8")

    with pytest.raises(IndexBuildError, match=message):
        build_index(
            documents=((manifest, paths),),
            output_directory=tmp_path / "build",
            dimensions=3,
            batch_size=1,
        )


def test_rejects_manifest_chunk_count_divergence(tmp_path: Path) -> None:
    manifest, paths = _local_input(tmp_path, vectors=((1.0, 0.0, 0.0),))
    manifest = manifest.model_copy(update={"chunk_count": 2, "embedded_chunks": 2})

    with pytest.raises(IndexBuildError, match="contagem divergente"):
        build_index(
            documents=((manifest, paths),),
            output_directory=tmp_path / "build",
            dimensions=3,
            batch_size=1,
        )


def test_failed_build_preserves_previous_outputs_and_removes_temporaries(tmp_path: Path) -> None:
    manifest, paths = _local_input(tmp_path / "input", vectors=((1.0, 0.0, 0.0),))
    output = tmp_path / "build"
    output.mkdir()
    expected = {
        "knowledge.index": b"previous-index",
        "chunks.jsonl": b"previous-chunks",
        "vector-map.jsonl": b"previous-map",
    }
    for name, payload in expected.items():
        (output / name).write_bytes(payload)
    paths.embeddings.write_bytes(b"{\n")

    with pytest.raises(IndexBuildError):
        build_index(
            documents=((manifest, paths),),
            output_directory=output,
            dimensions=3,
            batch_size=1,
        )

    assert {name: (output / name).read_bytes() for name in expected} == expected
    assert list(output.glob(".*.tmp")) == []


@pytest.mark.parametrize(
    ("index_factory", "dimensions", "chunk_count", "message"),
    [
        (lambda: faiss.IndexFlatL2(3), 3, 1, "estrutura inesperada"),
        (lambda: faiss.IndexIDMap(faiss.IndexFlatIP(3)), 3, 1, "estrutura inesperada"),
        (lambda: faiss.IndexFlatIP(3), 2, 1, "estrutura inesperada"),
        (lambda: faiss.IndexFlatIP(3), 3, 2, "estrutura inesperada"),
    ],
)
def test_reconstruction_rejects_wrong_faiss_contract(
    tmp_path: Path,
    index_factory,
    dimensions: int,
    chunk_count: int,
    message: str,
) -> None:
    index = index_factory()
    if int(index.ntotal) == 0:
        vector = np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32)
        if type(index).__name__ == "IndexIDMap":
            index.add_with_ids(vector, np.asarray([7], dtype=np.int64))
        else:
            index.add(vector)
    path = tmp_path / "knowledge.index"
    faiss.write_index(index, str(path))

    with pytest.raises(IndexBuildError, match=message):
        validate_faiss_index(path, dimensions=dimensions, chunk_count=chunk_count)


def test_reconstruction_rejects_non_normalized_vectors(tmp_path: Path) -> None:
    index = faiss.IndexFlatIP(3)
    index.add(np.asarray([[2.0, 0.0, 0.0]], dtype=np.float32))
    path = tmp_path / "knowledge.index"
    faiss.write_index(index, str(path))

    with pytest.raises(IndexBuildError, match="não normalizado"):
        validate_faiss_index(path, dimensions=3, chunk_count=1)


@pytest.mark.parametrize(("dimensions", "chunk_count"), [(0, 1), (3, 0), (-1, 1), (3, -1)])
def test_reconstruction_rejects_invalid_expected_shape(
    tmp_path: Path,
    dimensions: int,
    chunk_count: int,
) -> None:
    path = tmp_path / "unused.index"
    with pytest.raises(IndexBuildError, match="inválida"):
        validate_faiss_index(path, dimensions=dimensions, chunk_count=chunk_count)
