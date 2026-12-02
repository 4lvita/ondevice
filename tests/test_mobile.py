import unittest
from unittest.mock import patch

from benchmark.grounding import payload
from benchmark.mobile_data import normalize
from benchmark.navigation import evaluate


class MobileTests(unittest.TestCase):
    def test_pixel_xyxy(self):
        self.assertEqual(normalize([20,80,40,100],100,200),[.2,.4,.4,.5])
        with self.assertRaises(ValueError):
            normalize([20,80,40,300],100,200)

    def test_type_and_target(self):
        row=dict(reference_action={"action_type":"click","x":40,"y":45},bbox_xyxy_norm=[.2,.4,.4,.5])
        result=evaluate('{"action_type":"click","point":[400,500]}',row)
        self.assertTrue(result["correct"])
        miss=evaluate('{"action_type":"click","point":[401,500]}',row)
        self.assertTrue(miss["type_correct"])
        self.assertFalse(miss["correct"])
        with self.assertRaises(ValueError):
            evaluate('{"action_type":"click","point":[1,NaN]}',row)

    def test_arguments(self):
        row=dict(reference_action={"action_type":"scroll","direction":"up"})
        self.assertFalse(evaluate('{"action_type":"scroll","direction":"down"}',row)["correct"])
        self.assertFalse(evaluate('{"action_type":"wait"}',row)["type_correct"])

    @patch('benchmark.grounding.image_url',return_value="data:image/png;base64,img")
    def test_no_answer_leak(self, image):
        row=dict(task_type="next_action",instruction="Add a timer",reference_action={"action_type":"input_text","text":"SECRET"},
                 image="pic",image_sha256="hash",bbox_xyxy_norm=[.321,.321,.321,.321])
        messages=str(payload("owl2",row,"evaluation")["messages"])
        self.assertIn("Add a timer",messages)
        self.assertNotIn("SECRET",messages)
        self.assertNotIn("0.321",messages)

    def test_mobimind_center(self):
        from benchmark.mobimind import grounding_point
        self.assertEqual(grounding_point('{"action":"click","parameters":{"bbox":[100,200,300,400]}}'),[.2,.3])
        with self.assertRaises(ValueError):
            grounding_point('{"action":"click","parameters":{"bbox":[300,200,100,400]}}')

    def test_native_keys(self):
        from benchmark.mobimind import grounding_point
        self.assertEqual(grounding_point('{" action":"click","parameters":{"bbox":[64,228,387,667]}}'),[.2255,.4475])
        with self.assertRaises(ValueError):
            grounding_point('{"action":"click"," action":"done","parameters":{}}')
