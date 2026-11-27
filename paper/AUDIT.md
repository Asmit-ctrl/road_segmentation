# Evaluation provenance

The DeepGlobe tables use the trained-here 256-pixel run and the subsequent confidence-only replay on its held-out split. The replay used validation-only policy selection and was conducted after the test outcome had been inspected. The SpaceNet tables use the 48-tile registered reserve, excluding prior evaluated cohorts. The same DeepGlobe checkpoints and thresholds were transferred without fitting or selecting policies on SpaceNet.

The external loader used tifffile and a WGS84 UTM projection because the installed Rasterio extension was blocked by Windows. The reference mask uses pixel-center inclusion within a two-meter buffer. APLS uses the pinned scorer and native vector references. Protocol hashes, city summaries and the paired interval are in results/spacenet_reserve_summary.json. External timings were not measured. Sampled false-pair counts do not represent counts of physical junctions.
