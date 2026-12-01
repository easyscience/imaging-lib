# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
import pytest

from easyimaging.sample_model import Atoms
from easyimaging.sample_model import SampleModel
from easyimaging.sample_model import SampleProperties
from easyimaging.sample_model.crystals import body_centered_cubic

IRON_LENGTH_A = 2.87


def _bragg_cutoff_bcc(length_a):
    # The largest d-spacing of a BCC lattice is d_110 = a / sqrt(2), so the last Bragg edge is at 2 * d_110 = sqrt(2) * a
    return np.sqrt(2) * length_a


class TestSampleModel:
    @pytest.fixture
    def lattice(self):
        return body_centered_cubic(length_a=IRON_LENGTH_A, atom=Atoms.Fe, debye_temperature=400.0)

    @pytest.fixture
    def sample_properties(self):
        return SampleProperties(sample_thickness=1.0, temperature=300.0)

    @pytest.fixture
    def sample_model(self, lattice, sample_properties):
        return SampleModel(lattice=lattice, sample_properties=sample_properties)

    def test_spectrum_bragg_edge(self, sample_model):
        # When
        edge = _bragg_cutoff_bcc(IRON_LENGTH_A)
        # Then
        below_edge, above_edge = sample_model.spectrum([edge - 0.01, edge + 0.01]).values
        # Expect
        assert above_edge > 2 * below_edge  # Coherent Bragg scattering vanishes beyond the last edge

    def test_spectrum_follows_lattice_changes(self, sample_model):
        # When
        new_length_a = 3.0
        wavelength_between_edges = 0.5 * (_bragg_cutoff_bcc(IRON_LENGTH_A) + _bragg_cutoff_bcc(new_length_a))
        wavelengths = [wavelength_between_edges]
        before = sample_model.spectrum(wavelengths).values[0]
        # Then
        sample_model.lattice.length_a = new_length_a  # Moves the Bragg edge past the probed wavelength
        after = sample_model.spectrum(wavelengths).values[0]
        # Expect
        assert after < 0.5 * before

    def test_spectrum_follows_sample_thickness_changes(self, sample_model):
        # When
        wavelengths = [1.0, 2.0, 5.0]
        thin_spectrum = sample_model.spectrum(wavelengths)
        # Then
        sample_model.sample_properties.sample_thickness = 2.0
        thick_spectrum = sample_model.spectrum(wavelengths)
        # Expect
        assert np.allclose(thick_spectrum.values, thin_spectrum.values**2)  # Beer-Lambert law

    def test_spectrum_follows_temperature_changes(self, sample_model):
        # When
        wavelengths = [5.0, 8.0]  # Beyond the Bragg cutoff, inelastic scattering dominates
        transmissions = []
        # Then
        for temperature in (10.0, 300.0, 600.0):
            sample_model.sample_properties.temperature = temperature
            transmissions.append(sample_model.spectrum(wavelengths).values)
        # Expect
        assert np.all(transmissions[0] > transmissions[1])
        assert np.all(transmissions[1] > transmissions[2])
