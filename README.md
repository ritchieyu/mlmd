# Large Time Step Molecular Dynamics With Graph Neural Networks

Implementation of COMP 561 final project at McGill University, taught by Prof. Mathieu Blanchette.<br>

We investigate graph convolutional networks (GCN) for error correction under large time step molecular dynamics.<br>

Below is the simulated annealing of the carbohydrate-recognition domain of the human langerin protein (PDB 3P5G) with implicit solvation.
We conducted this experiment under the canonical ensemble by decreasing temperature from 500K to 300K, over the course of 5 nanoseconds.
Expectedly, the structure becomes increasingly compact as temperature cools.
Data collected from this simulation was then used to develop the GCN.

<p align="center">
  <video src="https://github.com/user-attachments/assets/6089e8cc-2247-468c-927a-0d84d6f3bb00" controls width="600" height="400">
</video>
</p>
