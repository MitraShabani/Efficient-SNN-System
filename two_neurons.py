
import torch
import snntorch as snn

neuron1 = snn.Leaky(beta=0.5, threshold=0.8)
neuron2 = snn.Leaky(beta=0.5, threshold=0.8)

membrane1 = neuron1.init_leaky()
membrane2 = neuron2.init_leaky()

inputs1 = torch.tensor([0.4, 0.5, 0.6, 0.3, 0.8])
inputs2 = torch.tensor([0.3, 0.4, 0.5, 0.2, 0.6])

weight1 = 0.5
weight2 = 0.5

for t in range(len(inputs1)):
    # first neuron receives input from inputs1
    spike1, membrane1 = neuron1(inputs1[t], membrane1)

    # second neuron receives input from the first neuron and inputs2
    external_spike = inputs2[t]
    input_neuron2 = spike1 * weight1 + external_spike * weight2
    spike2, membrane2 = neuron2(input_neuron2, membrane2)

    print(
        f"Time: {t} | "
        f"Neuron 1 spike: {spike1.item():.0f} | "
        f"External input: {external_spike.item():.1f} | "
        f"Neuron 2 input: {input_neuron2.item():.2f} | "
        f"Neuron 2 spike: {spike2.item():.0f}"
    )
