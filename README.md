# vectfit

Rational macromodels of multiport frequency responses in Rust.

It fits sampled responses (S, Y or Z parameters over frequency) with a common set of poles, using fast relaxed vector fitting (Gustavsen and Semlyen; relaxed pole relocation after Gustavsen; multiport after Deschrijver). The model order is chosen automatically by adding and skimming poles (Grivet-Talocia and Bandinu). The models can be checked and enforced for passivity, and exported as deterministic Verilog-A.

The [two-response test](src/lib.rs) fits two conjugate pole pairs to 60 samples per response. The circles mark the samples and the lines show the fitted magnitudes.

![Two frequency responses fitted with four shared poles.](figures/response.svg)

The crate takes its dense linear algebra from `rslab`, its workers from `rspool` and its instrumentation from `rsprobe`. The fit runs on the workers that the caller lends with `rspool::install`, and on the calling thread where none are lent. It is bit-identical across thread counts. The phases of a fit are `rsprobe` scopes, and its steps are `rsprobe` events at the level DEBUG.

It is a Rust port of the Python implementation [Vectorfitting](https://github.com/milanofthe/Vectorfitting).

## License

MIT
