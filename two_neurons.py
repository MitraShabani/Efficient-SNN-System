
import torch
import snntorch as snn

neuron1 = snn.Leaky(beta=0.5, threshold=0.8)
neuron2 = snn.Leaky(beta=0.5, threshold=0.8)

membrane1 = neuron1.init_leaky()
membrane2 = neuron2.init_leaky()

inputs = torch.tensor([0.4, 0.5, 0.6, 0.3, 0.8])

weight = 0.9

for t in range(len(inputs)):

    spike1, membrane1 = neuron1(inputs[t], membrane1)

    input2 = spike1 * weight
    spike2, membrane2 = neuron2(input2, membrane2)

    print(
        f"Time: {t} | "
        f"Neuron 1: {spike1.item():.0f} | "
        f"Neuron 2 input: {input2.item():.1f} | "
        f"Neuron 2: {spike2.item():.0f}"
    )
