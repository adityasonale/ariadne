"""Embedding facade (dense + BM25 sparse) and chunking (plain-text splitter, Docling structure)."""

from __future__ import annotations

import unittest

from src.chunking import Chunker
from src.chunking.text_splitter import split_text
from src.embedding import Embedder
from src.embedding.sparse import tokenize
from src.models import Document
from tests.helpers import FakeDense, WordTokenizer, chunking_config, embedding_config


def words(text: str) -> int:
    return len(text.split())


class SparseTest(unittest.TestCase):
    def setUp(self) -> None:
        self.e = Embedder(embedding_config(), FakeDense())

    def test_tokenize_drops_stopwords_and_possessives(self) -> None:
        self.assertEqual(tokenize("The company's EBITDA rose in Q3 2023, per Item 7A."),
                         ["company", "ebitda", "rose", "q3", "2023", "per", "item", "7a"])

    def test_document_weights_saturate(self) -> None:
        once, = self.e.sparse_documents(["revenue"])
        many, = self.e.sparse_documents([" ".join(["revenue"] * 50)])
        self.assertEqual(once.indices, many.indices)
        self.assertGreater(many.values[0], once.values[0])
        self.assertLess(many.values[0], self.e.config.bm25_k1 + 1)   # BM25 tf ceiling

    def test_query_terms_weigh_one_and_match_document_indices(self) -> None:
        q = self.e.sparse_query("net revenue revenue")
        d, = self.e.sparse_documents(["Net revenue grew."])
        self.assertEqual(q.values, [1.0, 1.0])
        self.assertTrue(set(q.indices) <= set(d.indices))

    def test_stopword_only_query_is_empty(self) -> None:
        self.assertEqual(self.e.sparse_query("what is the").indices, [])


class EmbedderTest(unittest.TestCase):
    def test_query_instruction_only_on_queries(self) -> None:
        dense = FakeDense()
        e = Embedder(embedding_config(), dense)
        e.embed_documents(["a passage"])
        e.embed_query("a question")
        self.assertEqual(dense.inputs, ["a passage", "query: a question"])

    def test_fingerprint_names_model_and_sparse_settings(self) -> None:
        a = Embedder(embedding_config(), FakeDense(name="m1")).fingerprint
        b = Embedder(embedding_config(), FakeDense(name="m2")).fingerprint
        c = Embedder(embedding_config().model_copy(update={"bm25_k1": 2.0}), FakeDense(name="m1")).fingerprint
        self.assertEqual(len({a, b, c}), 3)


class TextSplitterTest(unittest.TestCase):
    def test_packs_paragraphs_up_to_budget(self) -> None:
        text = "one two three\n\nfour five\n\nsix seven eight nine"
        self.assertEqual(split_text(text, 5, words), ["one two three\n\nfour five", "six seven eight nine"])

    def test_long_paragraph_splits_on_sentences_then_words(self) -> None:
        text = "A b c d. E f g h. " + " ".join(f"w{i}" for i in range(12))
        chunks = split_text(text, 5, words)
        self.assertTrue(all(words(c) <= 5 for c in chunks), chunks)
        self.assertEqual(" ".join(chunks).split(), text.split())   # nothing lost or reordered

    def test_empty(self) -> None:
        self.assertEqual(split_text("  \n\n ", 10, words), [])


class ChunkerTest(unittest.TestCase):
    def test_plain_text_chunks_are_numbered(self) -> None:
        c = Chunker(chunking_config(4), "words", WordTokenizer())
        chunks = c.chunk(Document(doc_id="h1", source="", text="a b c\n\nd e f\n\ng"))
        self.assertEqual([(x.chunk_id, x.index, x.text) for x in chunks],
                         [("h1:0", 0, "a b c"), ("h1:1", 1, "d e f\n\ng")])

    def test_fingerprint_tracks_budget_and_tokenizer(self) -> None:
        a = Chunker(chunking_config(100), "t1", WordTokenizer()).fingerprint
        self.assertNotEqual(a, Chunker(chunking_config(200), "t1", WordTokenizer()).fingerprint)
        self.assertNotEqual(a, Chunker(chunking_config(100), "t2", WordTokenizer()).fingerprint)

    def test_embed_text_carries_heading_path(self) -> None:
        c = Chunker(chunking_config(), "words", WordTokenizer()).chunk(Document(doc_id="h", source="", text="x"))[0]
        self.assertEqual(c.embed_text, "x")
        self.assertEqual(c.model_copy(update={"section": "Item 7 > Liquidity"}).embed_text, "Item 7 > Liquidity\nx")


class EpigraphTest(unittest.TestCase):
    """Epigraphs Docling labelled as headings are merged back into the text (cases seen in a real book)."""

    @staticmethod
    def doc(*items: tuple[str, str]) -> dict:
        texts = [{"self_ref": f"#/texts/{i}", "label": label, "text": text, "orig": text,
                  **({"level": 1} if label == "section_header" else {})}
                 for i, (label, text) in enumerate(items)]
        return {"texts": texts, "groups": [], "body": {"children": [{"$ref": f"#/texts/{i}"} for i in range(len(texts))]}}

    def merged(self, *items: tuple[str, str]) -> list[tuple[str, str]]:
        from src.chunking.docling_chunker import merge_epigraphs

        return [(t["label"], t["text"]) for t in merge_epigraphs(self.doc(*items))["texts"]]

    def test_quote_heading_becomes_text(self) -> None:
        self.assertEqual(
            self.merged(("section_header", "Batman & Robin (1997 Motion Picture)"),
                        ("section_header", '"This is why Superman works alone."'),
                        ("text", "-Batman (George Clooney) Because the film...")),
            [("section_header", "Batman & Robin (1997 Motion Picture)"),
             ("text", '"This is why Superman works alone."'),
             ("text", "-Batman (George Clooney) Because the film...")])

    def test_title_with_attached_quote_is_split(self) -> None:
        self.assertEqual(
            self.merged(("section_header", 'Batman Forever (1995 Motion Picture) "I\'ll bring the wine. '
                                           'You bring your scarred psyche."'),
                        ("text", "-Dr. Chase Meridian (Nicole Kidman) When Tim Burton...")),
            [("section_header", "Batman Forever (1995 Motion Picture)"),
             ("text", '"I\'ll bring the wine. You bring your scarred psyche." '
                      "-Dr. Chase Meridian (Nicole Kidman) When Tim Burton...")])

    def test_quote_fragments_become_text(self) -> None:
        for fragment in ['physically. God, h-how I envy him-how I hate him." -Hugo Strange in Batman #11',
                         'Batman."']:
            self.assertEqual(self.merged(("section_header", fragment))[0][0], "text", fragment)

    def test_real_headings_kept(self) -> None:
        for heading in ['The "Superstitious, Cowardly Lot"', "Why the Mask?", "The Trauma"]:
            self.assertEqual(self.merged(("section_header", heading), ("text", "Body text."))[0],
                             ("section_header", heading))

    def test_input_not_modified(self) -> None:
        from src.chunking.docling_chunker import merge_epigraphs

        doc = self.doc(("section_header", '"A quote."'))
        merge_epigraphs(doc)
        self.assertEqual(doc["texts"][0]["label"], "section_header")


class DoclingChunkingTest(unittest.TestCase):
    """Structure-aware path, with a DoclingDocument built in code and the real bge tokenizer (if cached)."""

    def test_headings_and_pages(self) -> None:
        try:
            from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
            from docling_core.types.doc import BoundingBox, DocItemLabel, DoclingDocument, ProvenanceItem

            tok = HuggingFaceTokenizer.from_pretrained("BAAI/bge-base-en-v1.5", max_tokens=64)
        except Exception as e:  # noqa: BLE001
            self.skipTest(f"docling-core or the bge tokenizer unavailable: {e}")

        doc = DoclingDocument(name="filing")
        doc.add_page(page_no=3, size={"width": 600, "height": 800})

        def prov(text: str) -> ProvenanceItem:
            return ProvenanceItem(page_no=3, bbox=BoundingBox(l=0, t=0, r=1, b=1), charspan=(0, len(text)))

        doc.add_heading("Item 7. Management's Discussion", level=1, prov=prov("h"))
        doc.add_heading("Liquidity", level=2, prov=prov("h"))
        body = "Cash and equivalents were $4.2 billion at year end, up from $3.1 billion."
        doc.add_text(label=DocItemLabel.TEXT, text=body, prov=prov(body))

        chunks = Chunker(chunking_config(64), "bge", tok).chunk(Document(doc_id="h", source="", text=""),
                                                              native=doc.export_to_dict())
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].text, body)
        self.assertEqual(chunks[0].page, 3)
        self.assertEqual(chunks[0].section, "Item 7. Management's Discussion > Liquidity")
