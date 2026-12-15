# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

import warnings

import NCrystal as nc
import numpy as np
import scipp as sc

from ..lattice import Lattice
from ..lattice import LatticeWarning
from ..sample_properties import SampleProperties


class NCrystalCalculator:
    """The NCrystal calculator for handling neutron scattering calculations."""

    def __init__(self, lattice: Lattice, sample_properties: SampleProperties):
        if not isinstance(lattice, Lattice):
            raise TypeError('lattice must be an instance of Lattice')
        if not isinstance(sample_properties, SampleProperties):
            raise TypeError('sample_properties must be an instance of SampleProperties')
        self.lattice = lattice
        self.sample_properties = sample_properties

    def setup_material(self, lattice, sample_properties, d_cutoff):
        material = nc.NCMATComposer()
        # Set up the NCrystal lattice
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', category=LatticeWarning)
            spacegroup_dataset = lattice._validate_lattice()
        # Get the standard lattice if not standardized
        if any(issubclass(warning.category, LatticeWarning) for warning in caught):
            length_a, length_b, length_c, alpha, beta, gamma, atom_sites = lattice._standard_lattice(spacegroup_dataset)
            atoms = [(site[0].name + '_' + str(site[4]), site[1], site[2], site[3]) for site in atom_sites]
        else:
            # Get the values from the lattice and ensure all parameters are converted to the correct units for NCrystal
            length_a = round(lattice.length_a.full_value.to(unit='Å').value, 10)
            length_b = round(lattice.length_b.full_value.to(unit='Å').value, 10)
            length_c = round(lattice.length_c.full_value.to(unit='Å').value, 10)
            alpha = round(lattice.alpha.full_value.to(unit='deg').value, 10)
            beta = round(lattice.beta.full_value.to(unit='deg').value, 10)
            gamma = round(lattice.gamma.full_value.to(unit='deg').value, 10)
            atom_sites = lattice.atom_sites
            atoms = [
                (
                    atom_site.atom.name + '_' + str(round(atom_site.debye_temperature.full_value.to(unit='K').value, 6)),
                    atom_site.fract_a.value,
                    atom_site.fract_b.value,
                    atom_site.fract_c.value,
                )
                for atom_site in atom_sites
            ]
        spacegroup = spacegroup_dataset.number
        material.set_cellsg(a=length_a, b=length_b, c=length_c, alpha=alpha, beta=beta, gamma=gamma, spacegroup=spacegroup)
        material.set_atompos(atoms)
        # Set the dynamics and temperature
        temperature = sample_properties.temperature.full_value.to(unit='K').value
        material.set_default_temperature(temperature)
        unique_labels = set(atoms[i][0] for i in range(len(atoms)))
        for label in unique_labels:
            atom_name, debye_temp = label.rsplit('_', 1)
            material.set_dyninfo_vdosdebye(label=label, debye_temp=float(debye_temp))
            material.set_composition(label, atom_name)
        self.material = material
        ncmat = material.create_ncmat(verify_crystal_structure=False)  # Dangerous! We're skipping NCrystals checks for speed
        self.scatter = nc.directLoad(ncmat, cfg_params=f'dcutoff={d_cutoff:.10g}')

    def calculate(self, wavelengths: np.ndarray):
        # Cutoff d-planes which does not contribute to the spectrum.
        # NCrystal only supports d-cutoffs in the interval [1e-3, 1e5] Å.
        d_cutoff = 0.5 * np.min(wavelengths, initial=2e5) * (1 - 1e-6)
        self.setup_material(self.lattice, self.sample_properties, d_cutoff)
        number_density = sc.scalar(self.scatter.info.getNumberDensity(), unit='1/angstrom^3')
        cross_sections = sc.array(
            values=self.scatter.scatter.xsect(wl=wavelengths) + self.scatter.absorption.xsect(wl=wavelengths),
            dims=['wavelength'],
            unit='barn',
        )
        sample_thickness = sc.scalar(
            self.sample_properties.sample_thickness.full_value.to(unit='angstrom').value,
            unit='angstrom',
        )
        spectrum = np.exp((-number_density * cross_sections * sample_thickness).to(unit='1').values)
        return spectrum
