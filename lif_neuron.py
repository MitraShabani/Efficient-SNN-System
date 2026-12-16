
import torch
import snntorch as snn

# Input currents which will be received by the neuron over 10 time steps
current = torch.tensor([0.2, 0.3, 0.4, 0.5, 0.6,
                        0.7, 0.8, 0.3, 0.2, 0.5])

# Create a LIF neuron
""" three reset mechanisms: "none", "subtract", and "zero" """
lif = snn.Leaky(beta=0.5, threshold=0.8, reset_mechanism="none")

# Initial membrane potential
# (the neuron's internal state before receiving its first input)
membrane = lif.init_leaky()

# Simulate the neuron
for t in range(len(current)):
    spike, membrane = lif(current[t], membrane)

    print(
        f"Time: {t} | "
        f"Input: {current[t].item():.1f} | "
        f"Membrane: {membrane.item():.3f} | "
        f"Spike: {spike.item():.0f}"
    )
