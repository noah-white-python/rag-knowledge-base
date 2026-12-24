"""Index failure cases simulated without Chroma, network, or embedding models."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import config
from index_store import read_index, write_index


class IndexTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "chunks.json"
        self.enterContext(patch.object(config, "CHUNKS_FILE", self.path))
        self.chunks = [
            {"id": f"guide::{n}", "source": "guide", "chunk_index": n, "text": f"正文{n}"}
            for n in range(3)
        ]
        self.old = json.dumps(self.chunks).encode()
        self.path.write_bytes(self.old)
        self.client, self.model = Mock(), Mock()
        self.client.get_max_batch_size.return_value = 2
        self.collection = self.client.create_collection.return_value
        self.client.get_collection.return_value = self.collection
        self.collection.count.return_value = 3
        self.collection.get.side_effect = self.rows

    def rows(self, ids, include):
        self.assertEqual(include, ["documents", "metadatas"])
        rows = [c for c in reversed(self.chunks) if c["id"] in ids]
        return {"ids": [c["id"] for c in rows], "documents": [c["text"] for c in rows],
                "metadatas": [{"source": "guide", "chunk_index": c["chunk_index"]} for c in rows]}

    def test_legacy_snapshot_and_batched_replacement(self):
        self.assertEqual(read_index(self.client)[1], self.chunks)
        self.client.get_collection.assert_called_once_with(name=config.COLLECTION_NAME)
        name = write_index(self.client, self.model, self.chunks)
        self.assertNotEqual(name, config.COLLECTION_NAME)
        self.assertEqual([len(c.kwargs["ids"]) for c in self.collection.add.call_args_list], [2, 1])
        self.assertEqual(read_index(self.client)[1], self.chunks)
        self.client.get_collection.assert_called_with(name=name)
        self.client.delete_collection.assert_not_called()

    def test_batch_failure_leaves_old_snapshot(self):
        self.collection.add.side_effect = [None, RuntimeError("write failed")]
        with self.assertRaisesRegex(RuntimeError, "write failed"):
            write_index(self.client, self.model, self.chunks)
        self.assertEqual(self.path.read_bytes(), self.old)
        self.client.delete_collection.assert_not_called()

    def test_stale_text_with_matching_id_and_count(self):
        stale = [dict(c, text="过期正文") for c in self.chunks]
        with self.assertRaisesRegex(ValueError, "不一致"):
            write_index(self.client, self.model, stale)
        self.assertEqual(self.path.read_bytes(), self.old)
        self.path.write_text(json.dumps(stale), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "不一致"):
            read_index(self.client)

    def test_failed_rename_cleans_temp_file_and_preserves_snapshot(self):
        with patch("index_store.os.replace", side_effect=PermissionError), \
                self.assertRaises(PermissionError):
            write_index(self.client, self.model, self.chunks)
        self.assertEqual(self.path.read_bytes(), self.old)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_wrong_embedding_model_is_rejected(self):
        write_index(self.client, self.model, self.chunks)
        with patch.object(config, "EMBEDDING_MODEL", "other-model"), \
                self.assertRaisesRegex(ValueError, "模型"):
            read_index(self.client)

    def test_count_mismatch_before_publication(self):
        self.collection.count.return_value = 2
        with self.assertRaisesRegex(ValueError, "块数"):
            write_index(self.client, self.model, self.chunks)
        self.assertEqual(self.path.read_bytes(), self.old)
