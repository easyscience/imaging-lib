# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

import warnings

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
D_CUTOFF = 1.0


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

    @pytest.fixture
    def non_standard_hcp_lattice(self):
        sites = [
            AtomSite(atom=Atoms.Mg, fract_a=0.0, fract_b=0.0, fract_c=0.0, debye_temperature=300.0),
            AtomSite(atom=Atoms.Mg, fract_a=2 / 3, fract_b=1 / 3, fract_c=0.5, debye_temperature=300.0),
        ]
        return Lattice.hexagonal(length_a=3.21, length_c=5.21, atom_sites=sites)

    def test_init_valid(self, calculator, iron_lattice, sample_properties):
        # When Then Expect
        assert calculator.lattice is iron_lattice
        assert calculator.sample_properties is sample_properties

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

    def test_calculate_lattice_without_atom_sites_raises(self, sample_properties):
        # When
        lattice = Lattice.cubic(length_a=IRON_LENGTH_A)
        # Then
        calculator = NCrystalCalculator(lattice=lattice, sample_properties=sample_properties)  # The material is not set up yet
        # Expect
        with pytest.raises(LatticeError, match='at least one atom site'):
            calculator.calculate(np.array([1.0, 2.0]))

    def test_calculate_non_standardized_lattice_is_standardized_internally(self, non_standard_hcp_lattice, sample_properties):
        # When
        wavelengths = np.linspace(1.0, 8.0, 81)
        calculator = NCrystalCalculator(lattice=non_standard_hcp_lattice, sample_properties=sample_properties)
        standard_lattice = hexagonal_close_packed(length_a=3.21, length_c=5.21, atom=Atoms.Mg, debye_temperature=300.0)
        reference = NCrystalCalculator(lattice=standard_lattice, sample_properties=sample_properties).calculate(wavelengths)
        with pytest.warns(LatticeWarning, match='do not match the standardized positions'):
            assert standard_lattice.spacegroup == non_standard_hcp_lattice.spacegroup
        # Then
        with warnings.catch_warnings():
            warnings.simplefilter('error', category=LatticeWarning)
            transmission = calculator.calculate(wavelengths)
        # Expect
        assert np.allclose(transmission, reference)
        assert non_standard_hcp_lattice.atom_sites[0].fract_c.value == 0.0  # The lattice was not standardized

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
            (
                # beta is not fixed by the symmetry, so it must reach NCrystal unrounded
                lambda: Lattice(
                    length_a=3.0,
                    length_b=4.0,
                    length_c=5.0,
                    beta=105.123,
                    atom_sites=[AtomSite(atom=Atoms.Fe, fract_a=0.0, fract_b=0.0, fract_c=0.0, debye_temperature=400.0)],
                ),
                {'spacegroup': 10, 'a': 3.0, 'b': 4.0, 'c': 5.0, 'alpha': 90.0, 'beta': 105.123, 'gamma': 90.0, 'n_atoms': 1},
            ),
        ],
        ids=['bcc', 'hcp', 'zincblende', 'monoclinic'],
    )
    def test_setup_material_crystal_structure(self, lattice_factory, expected_structure, sample_properties):
        # When
        lattice = lattice_factory()
        calculator = NCrystalCalculator(lattice=lattice, sample_properties=sample_properties)
        # Then
        calculator.setup_material(lattice, sample_properties, d_cutoff=D_CUTOFF)
        structure = calculator.scatter.info.structure_info
        # Expect
        assert isinstance(calculator.material, nc.NCMATComposer)
        assert isinstance(calculator.scatter.info, nc.Info)
        for key, expected_value in expected_structure.items():
            assert structure[key] == pytest.approx(expected_value), key
        assert calculator.scatter.info.getNumberDensity() == pytest.approx(structure['n_atoms'] / structure['volume'])

    def test_setup_material_converts_lattice_units(self, sample_properties):
        # When
        sites = [
            AtomSite(atom=Atoms.Mg, fract_a=1 / 3, fract_b=2 / 3, fract_c=0.25, debye_temperature=300.0),
            AtomSite(atom=Atoms.Mg, fract_a=2 / 3, fract_b=1 / 3, fract_c=0.75, debye_temperature=300.0),
        ]
        lattice = Lattice(length_a=3.21, length_b=3.21, length_c=5.21, gamma=120.0, atom_sites=sites)
        # Converted back to Å and degrees these become 3.2099999999999995 and 119.99999999999999, which NCrystal rejects
        # for a hexagonal spacegroup unless they are rounded
        lattice.length_b.convert_unit('nm')
        lattice.gamma.convert_unit('rad')
        calculator = NCrystalCalculator(lattice=lattice, sample_properties=sample_properties)
        # Then
        calculator.setup_material(lattice, sample_properties, d_cutoff=D_CUTOFF)
        structure = calculator.scatter.info.structure_info
        # Expect
        assert structure['spacegroup'] == 194
        assert structure['b'] == structure['a'] == pytest.approx(3.21)
        assert structure['gamma'] == pytest.approx(120.0)
        # Checking that the parameters are still converted on the Lattice
        assert lattice.length_b.value == pytest.approx(0.321)  # 3.21 Å converted to nm
        assert lattice.gamma.value == pytest.approx(2 * np.pi / 3)  # 120° converted to rad

    def test_setup_material_temperature(self, iron_lattice):
        # When
        sample_properties = SampleProperties(sample_thickness=1.0, temperature=77.0)
        calculator = NCrystalCalculator(lattice=iron_lattice, sample_properties=sample_properties)
        # Then
        calculator.setup_material(iron_lattice, sample_properties, d_cutoff=D_CUTOFF)
        # Expect
        assert calculator.scatter.info.getTemperature() == pytest.approx(77.0)
        assert all(dyninfo.temperature == pytest.approx(77.0) for dyninfo in calculator.scatter.info.dyninfos)

    def test_setup_material_converts_temperature_units(self, iron_lattice):
        # When
        sample_properties = SampleProperties(sample_thickness=1.0, temperature=77.0)
        sample_properties.temperature.convert_unit('mK')
        calculator = NCrystalCalculator(lattice=iron_lattice, sample_properties=sample_properties)
        # Then
        calculator.setup_material(iron_lattice, sample_properties, d_cutoff=D_CUTOFF)
        # Expect
        assert calculator.scatter.info.getTemperature() == pytest.approx(77.0)
        # The calculator gets converted to K, the SampleProperties doesn't.
        assert sample_properties.temperature.value == pytest.approx(77000.0)

    def test_setup_material_debye_temperature(self, calculator, iron_lattice, sample_properties):
        # When Then
        calculator.setup_material(iron_lattice, sample_properties, d_cutoff=D_CUTOFF)
        dyninfos = calculator.scatter.info.dyninfos
        # Expect
        assert len(dyninfos) == 1  # Identical atoms with identical Debye temperatures form a single species
        assert isinstance(dyninfos[0], nc.Info.DI_VDOSDebye)
        assert dyninfos[0].debyeTemperature() == pytest.approx(400.0)

    def test_setup_material_converts_debye_temperature_units(self, calculator, iron_lattice, sample_properties):
        # When
        for site in iron_lattice.atom_sites:
            site.debye_temperature.convert_unit('mK')
        # Then
        calculator.setup_material(iron_lattice, sample_properties, d_cutoff=D_CUTOFF)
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
        calculator = NCrystalCalculator(lattice=lattice, sample_properties=sample_properties)
        # Then
        calculator.setup_material(lattice, sample_properties, d_cutoff=D_CUTOFF)
        info = calculator.scatter.info
        # Expect
        assert lattice.spacegroup == ('Pm-3m', 221)
        assert info.structure_info['spacegroup'] == 221
        assert sorted(dyninfo.debyeTemperature() for dyninfo in info.dyninfos) == [300.0, 400.0]
        assert sorted(fraction for fraction, _ in info.composition) == [0.5, 0.5]
        assert {atom_data.elementName() for _, atom_data in info.composition} == {'Fe'}

    def test_setup_material_multiple_elements(self, sample_properties):
        # When
        lattice = zincblende(length_a=5.65, atom1=Atoms.Ga, atom2=Atoms.As, debye_temperature1=300.0, debye_temperature2=250.0)
        calculator = NCrystalCalculator(lattice=lattice, sample_properties=sample_properties)
        # Then
        calculator.setup_material(lattice, sample_properties, d_cutoff=D_CUTOFF)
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
        calculator = NCrystalCalculator(lattice=lattice, sample_properties=sample_properties)
        # Then
        calculator.setup_material(lattice, sample_properties, d_cutoff=D_CUTOFF)
        # Expect
        ((fraction, atom_data),) = calculator.scatter.info.composition
        assert fraction == 1.0
        assert atom_data.Z() == 26
        assert atom_data.A() == 56

    def test_setup_material_d_cutoff(self, calculator, iron_lattice, sample_properties):
        # When Then
        calculator.setup_material(iron_lattice, sample_properties, d_cutoff=D_CUTOFF)
        info = calculator.scatter.info
        # Expect
        assert info.hklDLower() == pytest.approx(D_CUTOFF)
        assert info.nHKL() > 0
        assert all(hkl.d >= D_CUTOFF for hkl in info.hklObjects())

    def test_setup_material_rebuilds_material(self, calculator, iron_lattice, sample_properties):
        # When
        calculator.setup_material(iron_lattice, sample_properties, d_cutoff=D_CUTOFF)
        old_material = calculator.material
        sample_properties.temperature = 77.0
        iron_lattice.length_a = 3.0
        # Then
        calculator.setup_material(iron_lattice, sample_properties, d_cutoff=D_CUTOFF)
        # Expect
        assert calculator.material is not old_material
        assert calculator.scatter.info.getTemperature() == pytest.approx(77.0)
        assert calculator.scatter.info.structure_info['a'] == pytest.approx(3.0)

    def test_calculate_sets_up_material(self, calculator):
        # When Then
        transmission = calculator.calculate(np.array([1.0, 2.0, 4.0, 5.0]))
        # Expect
        assert transmission.shape == (4,)
        assert isinstance(calculator.material, nc.NCMATComposer)
        assert isinstance(calculator.scatter.info, nc.Info)
        assert calculator.scatter.info.structure_info['spacegroup'] == 229

    @pytest.mark.parametrize(
        'wavelengths',
        [np.array([1.0, 2.0, 4.0]), np.array([4.0, 2.0, 3.0]), np.array([3.0])],
        ids=['sorted', 'unsorted', 'single'],
    )
    def test_calculate_d_cutoff_is_half_the_shortest_wavelength(self, calculator, wavelengths):
        # When Then
        calculator.calculate(wavelengths)
        d_cutoff = calculator.scatter.info.hklDLower()
        # Expect
        half_shortest_wavelength = 0.5 * np.min(wavelengths)
        assert d_cutoff <= half_shortest_wavelength
        assert d_cutoff == pytest.approx(half_shortest_wavelength, rel=1e-5)

    def test_calculate_keeps_bragg_edge_at_the_shortest_wavelength(self, calculator):
        # When
        d_110 = IRON_LENGTH_A / np.sqrt(2)  # The largest d-spacing of a BCC lattice
        # Then
        calculator.calculate(np.array([2 * d_110]))  # The (110) Bragg edge is exactly at the shortest wavelength
        # Expect
        assert [hkl.d for hkl in calculator.scatter.info.hklObjects()] == [pytest.approx(d_110)]

    def test_calculate_follows_lattice_and_sample_properties_changes(self, calculator, iron_lattice, sample_properties):
        # When
        wavelengths = np.array([1.0, 2.0, 4.0, 5.0])
        old_transmission = calculator.calculate(wavelengths)
        old_material = calculator.material
        sample_properties.temperature = 77.0
        iron_lattice.length_a = 3.0
        # Then
        transmission = calculator.calculate(wavelengths)
        # Expect
        assert calculator.material is not old_material
        assert calculator.scatter.info.getTemperature() == pytest.approx(77.0)
        assert calculator.scatter.info.structure_info['a'] == pytest.approx(3.0)
        assert not np.allclose(transmission, old_transmission)

    def test_calculate_converts_thickness_units(self, iron_lattice, calculator):
        # When
        sample_properties_mm = SampleProperties(sample_thickness=1.0, temperature=300.0)
        sample_properties_mm.sample_thickness.convert_unit('mm')
        wavelengths = np.array([1.0, 2.0, 4.0, 5.0])
        # Then
        calculator_mm = NCrystalCalculator(lattice=iron_lattice, sample_properties=sample_properties_mm)
        transmission_mm = calculator_mm.calculate(wavelengths)
        # Expect
        assert sample_properties_mm.sample_thickness.value == pytest.approx(10.0)
        assert np.allclose(transmission_mm, calculator.calculate(wavelengths))
