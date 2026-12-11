import unittest
import numpy as np
from audit_endpoint_ambiguity import NearestEndpointReference
from graph_corridor import GraphCorridorReference


class EndpointSensitivityTest(unittest.TestCase):
    def test_nearest_choice_can_remove_existential_parallel_road_support(self):
        graph={'nodes':[[0,0],[0,10],[2,0],[2,10]],'edges':[[0,1],[2,3]]}
        path=np.linspace([0,0],[2,10],20)
        original=GraphCorridorReference(graph,scale=1)
        nearest=NearestEndpointReference(graph,scale=1)
        self.assertTrue(original.evaluate(path,4)['graph_supported_proxy'])
        self.assertFalse(nearest.evaluate(path,4)['graph_supported_proxy'])


if __name__=='__main__':unittest.main()
