# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

import NCrystal as nc
import numpy as np
import pytest

from easyimaging.sample_model import Atoms
from easyimaging.sample_model import AtomSite
from easyimaging.sample_model import Lattice
from easyimaging.sample_model import SampleProperties
from easyimaging.sample_model.calculators import NCrystalCalculator
from easyimaging.sample_model.crystals import body_centered_cubic
from easyimaging.sample_model.crystals import hexagonal_close_packed
from easyimaging.sample_model.crystals import zincblende
from easyimaging.sample_model.lattice import LatticeError
from easyimaging.sample_model.lattice import LatticeWarning

IRON_LENGTH_A = 2.87
# The largest d-spacing of a BCC lattice is d_110 = a / sqrt(2), so the last Bragg edge is at 2 * d_110 = sqrt(2) * a
IRON_BRAGG_CUTOFF = np.sqrt(2) * IRON_LENGTH_A


"""
Since the calculator is an internal object, in principle it should not be tested directly, only through the public API of the
sample model.
These unit tests exists primarily to ease tracking down changes in NCrystal behavior.

"""


class TestNCrystalCalculator:
    @pytest.fixture
    def iron_lattice(self):
        return body_centered_cubic(length_a=IRON_LENGTH_A, atom=Atoms.Fe, debye_temperature=400.0)

    @pytest.fixture
    def sample_properties(self):
        return SampleProperties(sample_thickness=1.0, temperature=300.0)

    @pytest.fixture
    def calculator(self, iron_lattice, sample_properties):
        return NCrystalCalculator(lattice=iron_lattice, sample_properties=sample_properties)

    def test_init_valid(self, calculator, iron_lattice, sample_properties):
        # When Then Expect
        assert calculator.lattice is iron_lattice
        assert calculator.sample_properties is sample_properties
        assert isinstance(calculator.material, nc.NCMATComposer)
        assert isinstance(calculator.scatter.info, nc.Info)

    @pytest.mark.parametrize('invalid_lattice', [None, 'Fe', 2.87], ids=['none', 'string', 'float'])
    def test_init_invalid_lattice(self, invalid_lattice, sample_properties):
        # When Then Expect
        with pytest.raises(TypeError, match='lattice must be an instance of Lattice'):
            NCrystalCalculator(lattice=invalid_lattice, sample_properties=sample_properties)

    @pytest.mark.parametrize('invalid_sample_properties', [None, 'thick', 1.0], ids=['none', 'string', 'float'])
    def test_init_invalid_sample_properties(self, iron_lattice, invalid_sample_properties):
        # When Then Expect
        with pytest.raises(TypeError, match='sample_properties must be an instance of SampleProperties'):
            NCrystalCalculator(lattice=iron_lattice, sample_properties=invalid_sample_properties)

    def test_init_lattice_without_atom_sites_raises(self, sample_properties):
        # When
        lattice = Lattice.cubic(length_a=IRON_LENGTH_A)
        # Then Expect
        with pytest.raises(LatticeError, match='at least one atom site'):
            NCrystalCalculator(lattice=lattice, sample_properties=sample_properties)

    def test_init_non_standardized_positions_raises(self, sample_properties):
        # When
        sites = [
            AtomSite(atom=Atoms.Mg, fract_a=0.0, fract_b=0.0, fract_c=0.0, debye_temperature=300.0),
            AtomSite(atom=Atoms.Mg, fract_a=2 / 3, fract_b=1 / 3, fract_c=0.5, debye_temperature=300.0),
        ]
        lattice = Lattice.hexagonal(length_a=3.21, length_c=5.21, atom_sites=sites)
        # Then Expect
        with (
            pytest.warns(LatticeWarning, match='do not match the standardized positions'),
            pytest.raises(nc.NCBadInput, match='Failed to verify crystal structure'),
        ):
            NCrystalCalculator(lattice=lattice, sample_properties=sample_properties)

    def test_init_non_standardized_positions_succeeds_after_standardizing(self, sample_properties):
        # When
        sites = [
            AtomSite(atom=Atoms.Mg, fract_a=0.0, fract_b=0.0, fract_c=0.0, debye_temperature=300.0),
            AtomSite(atom=Atoms.Mg, fract_a=2 / 3, fract_b=1 / 3, fract_c=0.5, debye_temperature=300.0),
        ]
        lattice = Lattice.hexagonal(length_a=3.21, length_c=5.21, atom_sites=sites)
        # Then
        lattice.standardize_positions()
        calculator = NCrystalCalculator(lattice=lattice, sample_properties=sample_properties)
        # Expect
        assert calculator.scatter.info.structure_info['spacegroup'] == 194

    @pytest.mark.parametrize(
        'lattice_factory, expected_structure',
        [
            (
                lambda: body_centered_cubic(length_a=2.87, atom=Atoms.Fe, debye_temperature=400.0),
                {'spacegroup': 229, 'a': 2.87, 'b': 2.87, 'c': 2.87, 'alpha': 90.0, 'beta': 90.0, 'gamma': 90.0, 'n_atoms': 2},
            ),
            (
                lambda: hexagonal_close_packed(length_a=3.21, length_c=5.21, atom=Atoms.Mg, debye_temperature=300.0),
                {
                    'spacegroup': 194,
                    'a': 3.21,
                    'b': 3.21,
                    'c': 5.21,
                    'alpha': 90.0,
                    'beta': 90.0,
                    'gamma': 120.0,
                    'n_atoms': 2,
                },
            ),
            (
                lambda: zincblende(
                    length_a=5.65, atom1=Atoms.Ga, atom2=Atoms.As, debye_temperature1=300.0, debye_temperature2=300.0
                ),
                {'spacegroup': 216, 'a': 5.65, 'b': 5.65, 'c': 5.65, 'alpha': 90.0, 'beta': 90.0, 'gamma': 90.0, 'n_atoms': 8},
            ),
        ],
        ids=['bcc', 'hcp', 'zincblende'],
    )
    def test_setup_material_crystal_structure(self, lattice_factory, expected_structure, sample_properties):
        # When
        lattice = lattice_factory()
        # Then
        calculator = NCrystalCalculator(lattice=lattice, sample_properties=sample_properties)
        structure = calculator.scatter.info.structure_info
        # Expect
        for key, expected_value in expected_structure.items():
            assert structure[key] == pytest.approx(expected_value), key
        assert calculator.scatter.info.getNumberDensity() == pytest.approx(structure['n_atoms'] / structure['volume'])

    def test_setup_material_converts_lattice_units(self, sample_properties):
        # When
        sites = [
            AtomSite(atom=Atoms.Fe, fract_a=0.0, fract_b=0.0, fract_c=0.0, debye_temperature=400.0),
            AtomSite(atom=Atoms.Fe, fract_a=0.5, fract_b=0.5, fract_c=0.5, debye_temperature=400.0),
        ]
        lattice = Lattice(length_a=2.87, length_b=2.87, length_c=2.87, atom_sites=sites)
        for length in (lattice.length_a, lattice.length_b, lattice.length_c):
            length.convert_unit('nm')
        for angle in (lattice.alpha, lattice.beta, lattice.gamma):
            angle.convert_unit('rad')
        # Then
        structure = NCrystalCalculator(lattice=lattice, sample_properties=sample_properties).scatter.info.structure_info
        # Expect
        assert structure['spacegroup'] == 229
        for key in ('a', 'b', 'c'):
            assert structure[key] == pytest.approx(2.87)
        for key in ('alpha', 'beta', 'gamma'):
            assert structure[key] == pytest.approx(90.0)
        # Checking that the parameters are still converted on the Lattice
        for length in (lattice.length_a, lattice.length_b, lattice.length_c):
            assert length.value == pytest.approx(0.287)  # 2.87 Å converted to nm
        for angle in (lattice.alpha, lattice.beta, lattice.gamma):
            assert angle.value == pytest.approx(np.pi / 2)  # 90° converted to rad

    def test_setup_material_temperature(self, iron_lattice):
        # When
        sample_properties = SampleProperties(sample_thickness=1.0, temperature=77.0)
        # Then
        calculator = NCrystalCalculator(lattice=iron_lattice, sample_properties=sample_properties)
        # Expect
        assert calculator.scatter.info.getTemperature() == pytest.approx(77.0)
        assert all(dyninfo.temperature == pytest.approx(77.0) for dyninfo in calculator.scatter.info.dyninfos)

    def test_setup_material_converts_temperature_units(self, iron_lattice):
        # When
        sample_properties = SampleProperties(sample_thickness=1.0, temperature=77.0)
        sample_properties.temperature.convert_unit('mK')
        # Then
        calculator = NCrystalCalculator(lattice=iron_lattice, sample_properties=sample_properties)
        # Expect
        assert calculator.scatter.info.getTemperature() == pytest.approx(77.0)
        # The calculator gets converted to K, the SampleProperties doesn't.
        assert sample_properties.temperature.value == pytest.approx(77000.0)

    def test_setup_material_debye_temperature(self, calculator):
        # When Then
        dyninfos = calculator.scatter.info.dyninfos
        # Expect
        assert len(dyninfos) == 1  # Identical atoms with identical Debye temperatures form a single species
        assert isinstance(dyninfos[0], nc.Info.DI_VDOSDebye)
        assert dyninfos[0].debyeTemperature() == pytest.approx(400.0)

    def test_setup_material_converts_debye_temperature_units(self, iron_lattice, sample_properties):
        # When
        for site in iron_lattice.atom_sites:
            site.debye_temperature.convert_unit('mK')
        # Then
        calculator = NCrystalCalculator(lattice=iron_lattice, sample_properties=sample_properties)
        # Expect
        dyninfos = calculator.scatter.info.dyninfos
        assert len(dyninfos) == 1  # Identical atoms with identical Debye temperatures form a single species
        assert [dyninfo.debyeTemperature() for dyninfo in dyninfos] == [pytest.approx(400.0)]
        for site in iron_lattice.atom_sites:
            assert site.debye_temperature.value == pytest.approx(400000.0)

    def test_setup_material_different_debye_temperatures_are_separate_species(self, sample_properties):
        # When
        sites = [
            AtomSite(atom=Atoms.Fe, fract_a=0.0, fract_b=0.0, fract_c=0.0, debye_temperature=400.0),
            AtomSite(atom=Atoms.Fe, fract_a=0.5, fract_b=0.5, fract_c=0.5, debye_temperature=300.0),
        ]
        lattice = Lattice.cubic(length_a=IRON_LENGTH_A, atom_sites=sites)
        # Then
        calculator = NCrystalCalculator(lattice=lattice, sample_properties=sample_properties)
        info = calculator.scatter.info
        # Expect
        assert lattice.spacegroup == ('Pm-3m', 221)
        assert calculator.scatter.info.structure_info['spacegroup'] == 221
        assert sorted(dyninfo.debyeTemperature() for dyninfo in info.dyninfos) == [300.0, 400.0]
        assert sorted(fraction for fraction, _ in info.composition) == [0.5, 0.5]
        assert {atom_data.elementName() for _, atom_data in info.composition} == {'Fe'}

    def test_setup_material_multiple_elements(self, sample_properties):
        # When
        lattice = zincblende(length_a=5.65, atom1=Atoms.Ga, atom2=Atoms.As, debye_temperature1=300.0, debye_temperature2=250.0)
        # Then
        calculator = NCrystalCalculator(lattice=lattice, sample_properties=sample_properties)
        info = calculator.scatter.info
        # Expect
        composition = {atom_data.elementName(): fraction for fraction, atom_data in info.composition}
        assert composition == {'Ga': pytest.approx(0.5), 'As': pytest.approx(0.5)}
        debye_temperatures = {dyninfo.atomData.elementName(): dyninfo.debyeTemperature() for dyninfo in info.dyninfos}
        assert debye_temperatures == {'Ga': pytest.approx(300.0), 'As': pytest.approx(250.0)}

    def test_setup_material_isotope(self, sample_properties):
        # When
        sites = [
            AtomSite(atom='Fe56', fract_a=0.0, fract_b=0.0, fract_c=0.0, debye_temperature=400.0),
            AtomSite(atom='Fe56', fract_a=0.5, fract_b=0.5, fract_c=0.5, debye_temperature=400.0),
        ]
        lattice = Lattice.cubic(length_a=IRON_LENGTH_A, atom_sites=sites)
        # Then
        calculator = NCrystalCalculator(lattice=lattice, sample_properties=sample_properties)
        # Expect
        ((fraction, atom_data),) = calculator.scatter.info.composition
        assert fraction == 1.0
        assert atom_data.Z() == 26
        assert atom_data.A() == 56

    def test_setup_material_rebuilds_material(self, calculator, iron_lattice, sample_properties):
        # When
        old_material = calculator.material
        sample_properties.temperature = 77.0
        iron_lattice.length_a = 3.0
        # Then
        calculator.setup_material(iron_lattice, sample_properties)
        # Expect
        assert calculator.material is not old_material
        assert calculator.scatter.info.getTemperature() == pytest.approx(77.0)
        assert calculator.scatter.info.structure_info['a'] == pytest.approx(3.0)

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

    def test_calculate_converts_thickness_units(self, iron_lattice, calculator):
        # When
        sample_properties_mm = SampleProperties(sample_thickness=1.0, temperature=300.0)
        sample_properties_mm.sample_thickness.convert_unit('mm')
        wavelengths = np.array([1.0, 2.0, 4.0, 5.0])
        # Then
        transmission_mm = NCrystalCalculator(lattice=iron_lattice, sample_properties=sample_properties_mm).calculate(
            wavelengths
        )
        # Expect
        assert sample_properties_mm.sample_thickness.value == pytest.approx(10.0)
        assert np.allclose(transmission_mm, calculator.calculate(wavelengths))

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
        wavelengths = np.array([IRON_BRAGG_CUTOFF - 0.01, IRON_BRAGG_CUTOFF + 0.01])
        # Then
        below_edge, above_edge = calculator.calculate(wavelengths)
        # Expect
        assert calculator.scatter.info.braggthreshold == pytest.approx(IRON_BRAGG_CUTOFF)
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
