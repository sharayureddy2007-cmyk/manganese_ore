# MANTLE-Manganese-Analysis-Nowcasting-Tool-for-Logistics-Exploration
User draws box on map
      ↓
Filter precomputed points → selected_pts
      ↓
Model 1 (per-point classifier) → ore_prob, has_ore per point
      ↓
Aggregate: count viable points → estimated_base_tonnes (geometric formula)
           average NDVI → mean_ndvi
      ↓
Model 2 (regional regressor) takes [mean_ndvi, rainfall, mining_activity, estimated_base_tonnes]
      ↓
predicted_production_tonnes → compare to DEMAND_BENCHMARK → shortfall + missing_tonnes
      ↓
JSON response: summary stats + heatmap points.
