import unittest
from src.optimization import optimize_allocation, monte_carlo

class OptimizationTests(unittest.TestCase):
    def setUp(self):
        self.demand = {"Product inquiry":40,"Billing inquiry":35,"Cancellation request":30,"Refund request":25,"Technical issue":20}
    def test_allocation_preserves_demand_and_capacity(self):
        allocation, objective = optimize_allocation(self.demand)
        self.assertEqual(list(allocation.sum(axis=1)), list(self.demand.values()))
        self.assertTrue((allocation.to_numpy() >= 0).all())
        self.assertLessEqual(allocation["AI"].sum(), 500)
        self.assertLessEqual(allocation["L1"].sum(), 240)
        self.assertLessEqual(allocation["Expert"].sum(), 90)
        self.assertGreater(objective, 0)
    def test_monte_carlo_output_shape(self):
        allocation, _ = optimize_allocation(self.demand)
        result = monte_carlo(allocation,n_sims=12,seed=7)
        self.assertEqual(len(result),12)
        self.assertTrue({"cost","waiting_proxy","escalation_rate","capacity_violation"}.issubset(result.columns))
        self.assertTrue((result["cost"] >= 0).all())

if __name__ == "__main__": unittest.main()
