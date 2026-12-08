from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

sentence = """Ionization potentials of 18.88 ± 0.18 V (Tube 1) and 17.33 ± 0.03 V (Tube 2), 19.8% and 10.0% over the permitted 15.76 V, were obtained by combining the break voltage with the extrapolated voltage-axis intercept of the linear fit, as required by the standard approach. (Van Atta, L. C., Meade, J. E., & Lamar, E. S. (1940). Measurement of an Ionization Potential. American Journal of Physics, 8(5), 322. doi:10.1119/1.1991599) reported this effect for this tube, and both overestimates trace to the same slight concave-downward curvature in the I2/3 vs. V data that persists well below the break."""

full = tokenizer(sentence)["input_ids"]
print("Full token count:", len(full))

truncated = tokenizer(sentence, truncation=True, max_length=128)["input_ids"]
print(tokenizer.decode(truncated))