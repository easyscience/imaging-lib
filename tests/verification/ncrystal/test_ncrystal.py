# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
import pytest

from easyimaging.sample_model import Atoms
from easyimaging.sample_model import SampleModel
from easyimaging.sample_model import SampleProperties
from easyimaging.sample_model.calculators import NCrystalCalculator
from easyimaging.sample_model.crystals import body_centered_cubic
from easyimaging.sample_model.crystals import hexagonal_close_packed

IRON_LENGTH_A = 2.87


def _bragg_cutoff_bcc(length_a):
    # The largest d-spacing of a BCC lattice is d_110 = a / sqrt(2), so the last Bragg edge is at 2 * d_110 = sqrt(2) * a
    return np.sqrt(2) * length_a


"""
This suite of tests verifies the physics and behaviour of the NCrystal calculator. This stands in tandem with the unit tests
which tests the coding and API.
"""


class TestNCrystal:
    @pytest.fixture
    def iron_lattice(self):
        return body_centered_cubic(length_a=IRON_LENGTH_A, atom=Atoms.Fe, debye_temperature=400.0)

    @pytest.fixture
    def sample_properties(self):
        return SampleProperties(sample_thickness=1.0, temperature=300.0)

    @pytest.fixture
    def sample_model(self, iron_lattice, sample_properties):
        return SampleModel(lattice=iron_lattice, sample_properties=sample_properties)

    @pytest.fixture
    def calculator(self, iron_lattice, sample_properties):
        return NCrystalCalculator(lattice=iron_lattice, sample_properties=sample_properties)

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

    def test_calculate_returns_transmission(self, calculator):
        # When
        wavelengths = np.linspace(0.5, 8.0, 50)
        # Then
        transmission = calculator.calculate(wavelengths)
        # Expect
        assert isinstance(transmission, np.ndarray)
        assert transmission.shape == wavelengths.shape
        assert np.all(np.isfinite(transmission))
        assert np.all((transmission > 0.0) & (transmission < 1.0))

    def test_calculate_doubling_thickness_squares_transmission(self, iron_lattice, calculator):
        # When
        thick_properties = SampleProperties(sample_thickness=2.0, temperature=300.0)
        wavelengths = np.array([1.0, 2.0, 4.0, 5.0])
        # Then
        thick_transmission = NCrystalCalculator(lattice=iron_lattice, sample_properties=thick_properties).calculate(
            wavelengths
        )
        # Expect
        assert np.allclose(thick_transmission, calculator.calculate(wavelengths) ** 2)

    def test_calculate_bragg_edge(self, calculator):
        # When
        wavelengths = np.array([_bragg_cutoff_bcc(IRON_LENGTH_A) - 0.01, _bragg_cutoff_bcc(IRON_LENGTH_A) + 0.01])
        # Then
        below_edge, above_edge = calculator.calculate(wavelengths)
        # Expect
        assert calculator.scatter.info.braggthreshold == pytest.approx(_bragg_cutoff_bcc(IRON_LENGTH_A))
        assert above_edge > 2 * below_edge  # Coherent Bragg scattering vanishes beyond the last edge

    def test_calculate_higher_temperature_lowers_transmission_beyond_bragg_cutoff(self, iron_lattice):
        # When
        wavelengths = np.array([5.0, 8.0])  # Beyond the Bragg cutoff, inelastic scattering dominates
        transmissions = []
        # Then
        for temperature in (10.0, 300.0, 600.0):
            sample_properties = SampleProperties(sample_thickness=1.0, temperature=temperature)
            transmissions.append(NCrystalCalculator(iron_lattice, sample_properties).calculate(wavelengths))
        # Expect
        assert np.all(transmissions[0] > transmissions[1])
        assert np.all(transmissions[1] > transmissions[2])

    @pytest.mark.parametrize(
        'lattice',
        [
            body_centered_cubic(length_a=IRON_LENGTH_A, atom=Atoms.Fe, debye_temperature=400.0),
            hexagonal_close_packed(length_a=3.21, length_c=5.21, atom=Atoms.Mg, debye_temperature=300.0),
        ],
        ids=['bcc', 'hcp'],
    )
    @pytest.mark.parametrize(
        'wavelengths', [np.arange(1.0, 6.0, 0.1), np.arange(4.0, 8.0, 0.1)], ids=['small_min', 'higgher_min']
    )
    def test_dcutoff_affects_transmission(self, lattice, wavelengths, monkeypatch):
        # When
        d_cutoff_low = 0.1
        calculator = NCrystalCalculator(
            lattice=lattice, sample_properties=SampleProperties(sample_thickness=1.0, temperature=300.0)
        )
        transmission_high = calculator.calculate(wavelengths)  # The d-cutoff is set from the shortest wavelength
        d_cutoff_high = calculator.scatter.info.hklDLower()
        # Then
        setup_material = calculator.setup_material
        monkeypatch.setattr(
            calculator,
            'setup_material',
            lambda lattice, sample_properties, d_cutoff: setup_material(lattice, sample_properties, d_cutoff=d_cutoff_low),
        )
        transmission_low = calculator.calculate(wavelengths)
        # Expect
        assert d_cutoff_high == pytest.approx(0.5 * np.min(wavelengths), rel=1e-5)
        assert calculator.scatter.info.hklDLower() == pytest.approx(d_cutoff_low)
        assert np.allclose(transmission_low, transmission_high)
