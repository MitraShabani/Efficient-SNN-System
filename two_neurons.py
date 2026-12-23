
import torch
import snntorch as snn
import math


neuron1 = snn.Leaky(beta=0.5, threshold=0.8)
neuron2 = snn.Leaky(beta=0.5, threshold=0.8)

membrane1 = neuron1.init_leaky()
membrane2 = neuron2.init_leaky()

inputs1 = torch.tensor([0.4, 0.5, 0.6, 0.3, 0.8])
inputs2 = torch.tensor([0.3, 0.4, 0.5, 0.2, 0.6])

weight1 = 1.0
weight2 = 0.5

"""we want Neuron2 to receive Neuron1's spike from the previous iteration
   Because we're demonstrating the potentiation rule of classical STDP."""
previous_spike1 = 0

t_pre = None
t_post = None
A_plus = 0.1
A_minus = 0.1
tau_plus = 20.0
tau_minus = 20.0

for t in range(len(inputs1)):
    # first neuron receives input from inputs1
    spike1, membrane1 = neuron1(inputs1[t], membrane1)

    # second neuron receives input from the first neuron and inputs2
    external_spike = inputs2[t]
    input_neuron2 = torch.tensor(previous_spike1 * weight1)
    spike2, membrane2 = neuron2(input_neuron2, membrane2)

    previous_spike1 = spike1

    if spike1.item() == 1:
        t_pre = t

    if spike2.item() == 1:
        t_post = t

    if t_pre is not None and t_post is not None:

        delta_t = t_post - t_pre

        # Potentiation rule: pre fires first Δw = A_+ e^(−Δt/τ_+ )
        if delta_t > 0:
            delta_w = A_plus * math.exp(-delta_t / tau_plus)
        # Depression rule: post fires first Δw = -A_- e^(Δt/τ_-)
        elif delta_t < 0:
            delta_w = -A_minus * math.exp(delta_t / tau_minus)

        else:
            delta_w = 0

        weight1 += delta_w

        t_pre = None
        t_post = None


    print(f"Time: {t} | Neuron 1 spike: {spike1.item()} | "
            f"Neuron 2 input: {input_neuron2.item():.2f} | "
            f"Neuron 2 membrane: {membrane2.item():.3f} | "
            f"Neuron 2 spike: {spike2.item()} | "
            f"Updated weight: {weight1:.4f}")


print("\n--- Second Simulation To Observe Neuron 2's Response ---")

membrane1 = neuron1.init_leaky()
membrane2 = neuron2.init_leaky()

previous_spike1 = 0

for t in range(len(inputs1)):
    spike1, membrane1 = neuron1(inputs1[t], membrane1)

    input_neuron2 = torch.tensor(previous_spike1 * weight1)
    spike2, membrane2 = neuron2(input_neuron2, membrane2)

    previous_spike1 = spike1

    print(
        f"Time: {t} | "
        f"Neuron 1 spike: {spike1.item()} | "
        f"Neuron 2 input: {input_neuron2.item():.4f} | "
        f"Neuron 2 spike: {spike2.item()}"
    )

print("\n--- Temporal Coding Experiment ---")

sequence_A = torch.tensor([0.6, 0.6, 0.0, 0.0, 0.0])
sequence_B = torch.tensor([0.6, 0.0, 0.6, 0.0, 0.0])

neuron_A = snn.Leaky(beta=0.5, threshold=0.8)
neuron_B = snn.Leaky(beta=0.5, threshold=0.8)

membrane_A = neuron_A.init_leaky()
membrane_B = neuron_B.init_leaky()

spike_times_A = []
spike_times_B = []

for t in range(len(sequence_A)):

    spike_A, membrane_A = neuron_A(
        sequence_A[t], membrane_A
    )

    spike_B, membrane_B = neuron_B(
        sequence_B[t], membrane_B
    )

    if spike_A.item() == 1:
        spike_times_A.append(t)

    if spike_B.item() == 1:
        spike_times_B.append(t)

    print(
        f"Time: {t} | "
        f"A membrane: {membrane_A.item():.3f} | "
        f"A spike: {spike_A.item()} | "
        f"B membrane: {membrane_B.item():.3f} | "
        f"B spike: {spike_B.item()}"
    )

print("Neuron A fired at:", spike_times_A)
print("Neuron B fired at:", spike_times_B)