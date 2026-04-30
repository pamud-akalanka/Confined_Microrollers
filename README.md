# confined-microrollers
This repository contains code to reproduce simulations and figures from the paper
> Bethmage, Pamud Akalanka, Ryker Fish, Brennan Sprinkle, and Michelle M. Driscoll. “Emergent Clusters in Strongly Confined Systems.” The Journal of Chemical Physics 164, no. 6 (2026): 064910. https://doi.org/10.1063/5.0310202.

Directories are numbered according to the figure they help recreate from the article. Some directories contain READMEs with more information on how to use each code.
1. domain_render creates a ray-traced visualization of the experimental and simulation configuration.
2. velocity_statistics plots MSDs and velocity distributions of experimental data.
3. Not included.
4. 
5. correlations_and_fields plots and compares averaged velocity fields from experiments and simulations.
6. 
7. 
8. flow_fields creates visualizations of velocity fields created by microrollers in confined suspensions.

## To use the code:
Use conda to create and activate the environment:
```
conda env create -f environment.yml
conda activate confined_rollers
```