import unittest

from llm_bench.client import SSEDecoder, extract_event


class StreamingTests(unittest.TestCase):
    def test_fragmented_crlf_and_multiple_frames(self):
        parser = SSEDecoder()
        self.assertEqual(parser.feed(b'data: {"choices":[{"token_'), [])
        events = parser.feed(b'ids":[7]}]}\r\n\r\ndata: [DONE]\n\n')
        self.assertEqual(extract_event(events[0])["ids"], [7])
        self.assertTrue(extract_event(events[1])["done"])
        parser.finish()

    def test_usage_and_finish_are_not_tokens(self):
        self.assertEqual(extract_event('{"choices":[],"usage":{"completion_tokens":2}}')["ids"], [])
        self.assertEqual(extract_event('{"choices":[{"finish_reason":"stop"}]}')["ids"], [])

    def test_grouped_ids_stay_grouped(self):
        event = extract_event('{"choices":[{"token_ids":[1,2]}]}')
        self.assertEqual(event["ids"], [1, 2])

    def test_errors_and_incomplete_frames(self):
        with self.assertRaises(ValueError):
            extract_event('{"error":{"message":"bad"}}')
        parser = SSEDecoder()
        parser.feed(b"data: incomplete")
        with self.assertRaises(ValueError):
            parser.finish()
        with self.assertRaises(ValueError):
            extract_event('{"choices":[{},{}]}')
