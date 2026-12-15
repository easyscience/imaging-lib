# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
import numbers
import warnings
from collections.abc import Sequence
from math import cos
from math import sin
from typing import TYPE_CHECKING
from typing import Any

import numpy as np
import spglib
from easyscience import Parameter
from easyscience import global_object
from easyscience.base_classes import EasyList
from easyscience.base_classes import ModelBase
from easyscience.variable.descriptor_base import DescriptorBase
from spglib.error import SpglibError

from .atom_site import AtomSite
from .lattice_viewer import plot_lattice

if TYPE_CHECKING:
    from spglib import Dataset as SpglibDataset

    from .atoms import Atom


class LatticeWarning(UserWarning):
    pass


class LatticeError(ValueError):
    pass


INFINITESIMAL = 1e-3
SYMMETRY_TOLERANCE = 0.01  # NCrystals hard-coded value


class Lattice(ModelBase):
    """A Lattice represents the periodic arrangement of atoms in a crystal structure, defined by its lattice
    parameters: (``length_a``, ``length_b``, ``length_c``), lattice-vector angles: (``alpha``, ``beta``, ``gamma``)
    and a sequence of [`AtomSite`][...atom_site.AtomSite] objects, with their corresponding [atomic species][...atoms.Atoms],
    occupying it.

    A [`Lattice`][.] object can currently be created in 3 ways of descending specificity:

    - Directly via the constructor by supplying all lattice parameters and atomic sites.
    - Using the [`cubic`][.cubic] or [`hexagonal`][.hexagonal] convenience methods for the corresponding lattice symmetries.
    Atomic sites still needs to be supplied manually.
    - With one of the crystal-structure convenience functions in the [`crystals`][...crystals] module, which
    additionally populates the [`AtomSite`][...atom_site.AtomSite] objects for common crystal structures.

    Example
    -------
    Creating a hexagonal close-packed (HCP) magnesium [Lattice][.]:

    **1. Directly via the constructor**

    ```python
    from easyimaging.sample_model import AtomSite, Atoms, Lattice

    lattice = Lattice(
        length_a=3.21,
        length_b=3.21,
        length_c=5.21,
        alpha=90.0,
        beta=90.0,
        gamma=120.0,
        atom_sites=[
            AtomSite(atom=Atoms.Mg, fract_a=0.0, fract_b=0.0, fract_c=0.0, debye_temperature=400.0),
            AtomSite(atom=Atoms.Mg, fract_a=2 / 3, fract_b=1 / 3, fract_c=0.5, debye_temperature=400.0),
        ],
    )
    ```

    **2. Using the [`hexagonal`][.hexagonal] convenience constructor**

    ```python
    from easyimaging.sample_model import AtomSite, Atoms, Lattice

    lattice = Lattice.hexagonal(
        length_a=3.21,
        length_c=5.21,
        atom_sites=[
            AtomSite(atom=Atoms.Mg, fract_a=0.0, fract_b=0.0, fract_c=0.0, debye_temperature=400.0),
            AtomSite(atom=Atoms.Mg, fract_a=2 / 3, fract_b=1 / 3, fract_c=0.5, debye_temperature=400.0),
        ],
    )
    ```

    **3. Using the [`hexagonal_close_packed`][...crystals.hexagonal_close_packed] constructor from the
    [`crystals`][...crystals] module**

    ```python
    from easyimaging.sample_model import Atoms
    from easyimaging.sample_model.crystals import hexagonal_close_packed

    lattice = hexagonal_close_packed(
        length_a=3.21,
        length_c=5.21,
        atom=Atoms.Mg,
        debye_temperature=400.0,
    )
    ```
    """

    def __init__(
        self,
        length_a: numbers.Real,
        length_b: numbers.Real,
        length_c: numbers.Real,
        alpha: numbers.Real = 90.0,
        beta: numbers.Real = 90.0,
        gamma: numbers.Real = 90.0,
        atom_sites: Sequence[AtomSite] | None = None,
        unique_name: str | None = None,
        display_name: str | None = None,
    ):
        """
        Initialize a Lattice instance.

        Parameters
        ----------
        length_a : float | int
            The a-component of the lattice parameter in Å.
        length_b : float | int
            The b-component of the lattice parameter in Å.
        length_c : float | int
            The c-component of the lattice parameter in Å.
        alpha : float | int
            The angle between the $\\vec{b}$ and $\\vec{c}$ lattice vectors (in degrees).
        beta : float | int
            The angle between the $\\vec{a}$ and $\\vec{c}$ lattice vectors (in degrees).
        gamma : float | int
            The angle between the $\\vec{a}$ and $\\vec{b}$ lattice vectors (in degrees).
        atom_sites : Sequence[AtomSite] | None
            A sequence of [`AtomSite`][....AtomSite] objects to insert into the lattice.
        unique_name : str | None
            A unique identifier for the [`Lattice`][..]. Defaults to ``'Lattice'`` appended by a unique integer.
        display_name : str | None
            A prettily formatted name for the [`Lattice`][..]. Defaults to [`unique_name`][..unique_name] if not provided.

        Raises
        ------
        ValueError
            If any of ``length_a``, ``length_b``, or ``length_c`` is not positive and non-zero.<br>
            If any of ``alpha``, ``beta``, or ``gamma`` is not between 0 and 180 degrees.
        TypeError
            If any of ``length_a``, ``length_b``, or ``length_c`` is not a numeric value.<br>
            If any of ``alpha``, ``beta``, or ``gamma`` is not a numeric value.<br>
            If ``atom_sites`` is provided and is not a sequence of [`AtomSite`][....atom_site.AtomSite] objects.
        """
        for length, axis in ((length_a, 'a'), (length_b, 'b'), (length_c, 'c')):
            self._validate_length(length, axis)
        for angle, name in ((alpha, 'alpha'), (beta, 'beta'), (gamma, 'gamma')):
            self._validate_angle(angle, name)

        if atom_sites is not None:
            if not isinstance(atom_sites, Sequence) or not all(isinstance(site, AtomSite) for site in atom_sites):
                raise TypeError('atom_sites must be a sequence of AtomSite objects.')

        super().__init__(unique_name=unique_name, display_name=display_name)

        self._atom_sites = EasyList(
            *atom_sites if atom_sites else [],
            protected_types=AtomSite,
            unique_name=global_object.generate_unique_name(f'{self.unique_name}_atom_sites'),
        )
        self._atom_sites._default_unique_name = True  # This gets set to False by the super init
        self._length_a = self._create_length_parameter(length_a, 'a')
        self._length_b = self._create_length_parameter(length_b, 'b')
        self._length_c = self._create_length_parameter(length_c, 'c')
        self._alpha = self._create_angle_parameter(alpha, 'alpha')
        self._beta = self._create_angle_parameter(beta, 'beta')
        self._gamma = self._create_angle_parameter(gamma, 'gamma')

    @classmethod
    def cubic(
        cls,
        length_a: numbers.Real,
        atom_sites: Sequence[AtomSite] | None = None,
        unique_name: str | None = None,
        display_name: str | None = None,
    ) -> Lattice:
        """
        Create a cubic lattice with $a=b=c$ and $\\alpha=\\beta=\\gamma=90^\\circ$.

        Parameters
        ----------
        length_a : float | int
            The lattice constant of the cubic lattice in Å.
        atom_sites : Sequence[AtomSite] | None
            A sequence of [`AtomSite`][....AtomSite] objects to insert into the lattice.
        unique_name : str | None
            A unique identifier for the [`Lattice`][..]. Defaults to ``'CubicLattice'`` appended by a unique integer.
        display_name : str | None
            A prettily formatted name for the [`Lattice`][..]. Defaults to [`unique_name`][..unique_name] if not provided.

        Returns
        -------
        Lattice
            A new instance of a cubic [`Lattice`][..].

        Raises
        ------
        ValueError
            If ``length_a`` is not positive.
        TypeError
            If ``atom_sites`` is provided and is not a sequence of [`AtomSite`][....atom_site.AtomSite] objects.
        """
        default_unique_name = False
        if unique_name is None:
            unique_name = global_object.generate_unique_name('CubicLattice')
            default_unique_name = True
        lattice = cls(
            length_a=length_a,
            length_b=length_a,
            length_c=length_a,
            alpha=90.0,
            beta=90.0,
            gamma=90.0,
            atom_sites=atom_sites,
            unique_name=unique_name,
            display_name=display_name,
        )
        lattice._default_unique_name = default_unique_name
        lattice.length_b.make_dependent_on('length_a', {'length_a': lattice.length_a})
        lattice.length_c.make_dependent_on('length_a', {'length_a': lattice.length_a})
        # Lock the angles by making them dependent on a hidden parameter
        lattice._angle_lock = Parameter(
            value=90,
            unit='deg',
            min=INFINITESIMAL,
            max=180.0 - INFINITESIMAL,
            fixed=True,
        )
        lattice.alpha.make_dependent_on('angle_lock', {'angle_lock': lattice._angle_lock})
        lattice.beta.make_dependent_on('angle_lock', {'angle_lock': lattice._angle_lock})
        lattice.gamma.make_dependent_on('angle_lock', {'angle_lock': lattice._angle_lock})
        return lattice

    @classmethod
    def hexagonal(
        cls,
        length_a: numbers.Real,
        length_c: numbers.Real,
        atom_sites: Sequence[AtomSite] | None = None,
        unique_name: str | None = None,
        display_name: str | None = None,
    ) -> Lattice:
        """
        Create a hexagonal lattice with $a=b\\neq c$ and $\\alpha=\\beta=90^\\circ$, $\\gamma=120^\\circ$.

        Parameters
        ----------
        length_a : float | int
            The lattice constant of the a and b lattice vectors in angstrom.
        length_c : float | int
            The lattice constant of the c lattice vector in angstrom.
        atom_sites : Sequence[AtomSite] | None
            A sequence of [`AtomSite`][....AtomSite] objects to insert into the lattice.
        unique_name : str | None
            A unique identifier for the [`Lattice`][..]. Defaults to ``'HexagonalLattice'`` appended by a unique integer.
        display_name : str | None
            A prettily formatted name for the [`Lattice`][..]. Defaults to [`unique_name`][..unique_name] if not provided.

        Returns
        -------
        Lattice
            A new instance of a hexagonal [`Lattice`][..].

        Raises
        ------
        ValueError
            If ``length_a`` or ``length_c`` is not positive.
        TypeError
            If ``atom_sites`` is provided and is not a sequence of [`AtomSite`][....atom_site.AtomSite] objects.
        """
        default_unique_name = False
        if unique_name is None:
            unique_name = global_object.generate_unique_name('HexagonalLattice')
            default_unique_name = True
        lattice = cls(
            length_a=length_a,
            length_b=length_a,
            length_c=length_c,
            alpha=90.0,
            beta=90.0,
            gamma=120.0,
            atom_sites=atom_sites,
            unique_name=unique_name,
            display_name=display_name,
        )
        lattice._default_unique_name = default_unique_name
        lattice.length_b.make_dependent_on('length_a', {'length_a': lattice.length_a})
        # Lock the angles by making them dependent on a hidden parameter
        lattice._angle_lock = Parameter(
            value=90,
            unit='deg',
            min=INFINITESIMAL,
            max=180.0 - INFINITESIMAL,
            fixed=True,
        )
        lattice.alpha.make_dependent_on('angle_lock', {'angle_lock': lattice._angle_lock})
        lattice.beta.make_dependent_on('angle_lock', {'angle_lock': lattice._angle_lock})
        lattice.gamma.make_dependent_on('4*angle_lock/3', {'angle_lock': lattice._angle_lock})
        return lattice

    @property
    def length_a(self) -> Parameter:
        """The a-component of the lattice parameter.

        Parameters
        ----------
        value : int | float
            A positive non-zero number for the length, in Å.

        Returns
        -------
        Parameter
            The [`Parameter`][easyscience.variable.Parameter] representing the length of the lattice vector $\\vec{a}$.

        Raises
        ------
        ValueError
            If ``value`` is not positive and non-zero.
        TypeError
            If ``value`` is not a number.
        """
        return self._length_a

    @length_a.setter
    def length_a(self, value: numbers.Real):
        # Setters have no docstrings. They should be written in the getter docstring instead.
        self._validate_length(value, 'a')
        self._length_a.value = value

    @property
    def length_b(self) -> Parameter:
        """The b-component of the lattice parameter.

        Parameters
        ----------
        value : int | float
            A positive non-zero number, in Å.

        Returns
        -------
        Parameter
            The [`Parameter`][easyscience.variable.Parameter] representing the length of the lattice vector $\\vec{b}$.

        Raises
        ------
        ValueError
            If ``value`` is not positive and non-zero.
        TypeError
            If ``value`` is not a number.
        """
        return self._length_b

    @length_b.setter
    def length_b(self, value: numbers.Real):
        # Setters have no docstrings. They should be written in the getter docstring instead.
        self._validate_length(value, 'b')
        self._length_b.value = value

    @property
    def length_c(self) -> Parameter:
        """The c-component of the lattice parameter.

        Parameters
        ----------
        value : int | float
            A positive non-zero number, in Å.

        Returns
        -------
        Parameter
            The [`Parameter`][easyscience.variable.Parameter] representing the length of the lattice vector $\\vec{c}$.

        Raises
        ------
        ValueError
            If ``value`` is not positive and non-zero.
        TypeError
            If ``value`` is not a number.
        """
        return self._length_c

    @length_c.setter
    def length_c(self, value: numbers.Real):
        # Setters have no docstrings. They should be written in the getter docstring instead.
        self._validate_length(value, 'c')
        self._length_c.value = value

    @property
    def alpha(self) -> Parameter:
        """The angle between the $\\vec{b}$ and $\\vec{c}$ lattice vectors.

        Parameters
        ----------
        value : int | float
            A number between 0 and 180 degrees.

        Returns
        -------
        Parameter
            The [`Parameter`][easyscience.variable.Parameter] representing the angle between the $\\vec{b}$ and $\\vec{c}$
            lattice vectors.

        Raises
        ------
        ValueError
            If ``value`` is not between 0 and 180 degrees.
        TypeError
            If ``value`` is not a number.
        """
        return self._alpha

    @alpha.setter
    def alpha(self, value: numbers.Real):
        # Setters have no docstrings. They should be written in the getter docstring instead.
        self._validate_angle(value, 'alpha')
        self._alpha.value = value

    @property
    def beta(self) -> Parameter:
        """The angle between the $\\vec{a}$ and $\\vec{c}$ lattice vectors.

        Parameters
        ----------
        value : int | float
            A number between 0 and 180 degrees.

        Returns
        -------
        Parameter
            The [`Parameter`][easyscience.variable.Parameter] representing the angle between the $\\vec{a}$ and $\\vec{c}$
            lattice vectors.

        Raises
        ------
        ValueError
            If ``value`` is not between 0 and 180 degrees.
        TypeError
            If ``value`` is not a number.
        """
        return self._beta

    @beta.setter
    def beta(self, value: numbers.Real):
        # Setters have no docstrings. They should be written in the getter docstring instead.
        self._validate_angle(value, 'beta')
        self._beta.value = value

    @property
    def gamma(self) -> Parameter:
        """The angle between the $\\vec{a}$ and $\\vec{b}$ lattice vectors.

        Parameters
        ----------
        value : int | float
            A number between 0 and 180 degrees.

        Returns
        -------
        Parameter
            The [`Parameter`][easyscience.variable.Parameter] representing the angle between the $\\vec{a}$ and $\\vec{b}$
            lattice vectors.

        Raises
        ------
        ValueError
            If ``value`` is not between 0 and 180 degrees.
        TypeError
            If ``value`` is not a number.
        """
        return self._gamma

    @gamma.setter
    def gamma(self, value: numbers.Real):
        # Setters have no docstrings. They should be written in the getter docstring instead.
        self._validate_angle(value, 'gamma')
        self._gamma.value = value

    @property
    def atom_sites(self) -> EasyList:
        """The list of atomic sites in the lattice.<br> This attribute is **read-only**.

        The returned list is an [EasyList][easyscience.base_classes.EasyList] of
        [`AtomSite`][....atom_site.AtomSite] objects.
        To add or remove atomic sites to the lattice, interact directly with the returned list.

        Example
        -------
        ```python
        lattice.atom_sites.append(new_site)  # Add a new atomic site to the lattice
        lattice.atom_sites.remove('existing_site')  # Remove an existing atomic site
        ```

        Returns
        -------
        EasyList[AtomSite]
            A list of the atomic sites contained in the lattice.
        """
        return self._atom_sites

    @property
    def spacegroup(self) -> tuple[str, int]:
        """The space group of the lattice.

        The spacegroup is calculated with an **absolute** symmetry tolerance of 0.01 Å and it is represented in
        *Hermann-Mauguin* notation and *international* space group number.

        Returns
        -------
        tuple[str, int]
            The space group symbol and number of the lattice.

        Raises
        ------
        LatticeError
            If the lattice contains *no* atomic sites.<br>
            If the lattice structure is *invalid* and the space group cannot be determined.

        Warns
        -----
        LatticeWarning
            If the `Lattice` is a *valid* crystallographic lattice, but has *non*-standard atomic positions for its spacegroup.
            <br>
            If the `Lattice` is a *valid* crystallographic lattice, but has *non*-standard lattice vectors for its spacegroup.
            <br>
            If the `Lattice` is a *valid* crystallographic lattice, but has a different amount of atomic sites than its
            standard representation for it spacegroup.<br>
            See [`standardize_lattice`][..standardize_lattice].
        """
        spacegroup_dataset = self._validate_lattice()
        spacegroup_symbol = spacegroup_dataset.international
        spacegroup_number = spacegroup_dataset.number
        return spacegroup_symbol, spacegroup_number

    @property
    def lattice_vectors(self) -> list[list[float, float, float]]:
        """The three lattice vectors $\\vec{a}$, $\\vec{b}$ and $\\vec{c}$, defining the lattice.

        The lattice vectors are given in Cartesian coordinates in Å.<br>
        The Cartesian coordinate system is chosen such that $\\vec{a}$ always points along the $x$-axis, $\\vec{b}$ always lies
        in the $xy$-plane, and $\\vec{c}$ then completes the right-handed set.

        Returns
        -------
        list[list[float, float, float]]
            A list of the three 3-dimensional lattice vectors: ``[vector_a, vector_b, vector_c]``.
        """
        a = float(self.length_a.full_value.to(unit='angstrom').value)
        b = float(self.length_b.full_value.to(unit='angstrom').value)
        c = float(self.length_c.full_value.to(unit='angstrom').value)
        alpha = self._alpha.full_value.to(unit='rad').value
        beta = self._beta.full_value.to(unit='rad').value
        gamma = self._gamma.full_value.to(unit='rad').value
        vector_a = [a, 0.0, 0.0]
        vector_b = [b * cos(gamma), b * sin(gamma), 0.0]
        vector_c = [
            c * cos(beta),
            c * (cos(alpha) - cos(beta) * cos(gamma)) / sin(gamma),
            c * (1 - cos(beta) ** 2 - ((cos(alpha) - cos(beta) * cos(gamma)) / sin(gamma)) ** 2) ** 0.5,
        ]
        return [vector_a, vector_b, vector_c]

    @property
    def unique_name(self) -> str:
        """
        The unique identifier of the lattice object.

        Parameters
        ----------
        value : str
            The new unique name for the [lattice][..] object.

        Returns
        -------
        str
            The current unique name of the [lattice][..].

        Raises
        ------
        TypeError
            If ``value`` is not a string.
        ValueError
            If the new unique name is already in use.
        """
        return super().unique_name

    @unique_name.setter
    # Setters have no docstrings. They should be written in the getter docstring instead.
    def unique_name(self, value: str):
        super(Lattice, type(self)).unique_name.fset(self, value)

    @property
    def display_name(self) -> str:
        """
        The pretty display name of the lattice object.

        This name is used when the object is displayed in user interfaces and reports.

        Parameters
        ----------
        value : str | None
            The new display name for the [lattice][..] object.

        Returns
        -------
        str
            The current display name of the [lattice][..].

        Raises
        ------
        TypeError
            If ``value`` is not a string or ``None``.

        Notes
        -----
        If it has not been set, the [unique name][..unique_name] of the [lattice][..] object
        will be used as its display name.
        """
        return super().display_name

    @display_name.setter
    # Setters have no docstrings. They should be written in the getter docstring instead.
    def display_name(self, value: str):
        super(Lattice, type(self)).display_name.fset(self, value)

    def standardize_lattice(self) -> None:
        """
        Standardize the lattice according to its spacegroup.

        This method does 3 things to *standardize* the [Lattice][..] to the calculated [`spacegroup`][..spacegroup]:

        1. It *updates* the lattice parameters (lengths **and** angles) with those of the standard representation of the
        lattice's *spacegroup*.
        2. It **adds**/**removes** [AtomSites][....AtomSite] as *necessary* to match the unit cell of the *standard* lattice.
        3. It *shifts* the fractional coordinates of **all** [AtomSite][....AtomSite] objects in the [Lattice][..], to position
        them at their *standardized* positions for the determined spacegroup.

        Example
        -------
        An example which shows exactly what this method does and why it is necessary, is given in the "Spacegroup and
        visualization of the `Lattice`" section of the tutorial: [The **SampleModel** class](../../../tutorials/sample_model).

        Warning
        -------
        This method **replaces** all [`AtomSite`][....AtomSite] objects, **and** easyscience
        [`Parameters`][easyscience.Parameter] in the [Lattice][..]. <br>
        Any [**dependent**][easyscience.variable.Parameter.make_dependent_on] parameters will *need* to be made
        dependent **again**, after standardization, and **all** custom [Parameter][easyscience.Parameter] `min`/`max` bounds
        will *need* to be reapplied.

        Raises
        ------
        LatticeError
            If the lattice contains no atomic sites.<br>
            If the lattice structure is invalid and the space group cannot be determined.<br>
        """
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', category=LatticeWarning)
            spacegroup_dataset = self._validate_lattice()
        if not any(issubclass(warning.category, LatticeWarning) for warning in caught):
            return
        length_a, length_b, length_c, alpha, beta, gamma, atom_site_list = self._standard_lattice(spacegroup_dataset)
        self._length_a = self._create_length_parameter(length_a, 'a')
        self._length_b = self._create_length_parameter(length_b, 'b')
        self._length_c = self._create_length_parameter(length_c, 'c')
        self._alpha = self._create_angle_parameter(alpha, 'alpha')
        self._beta = self._create_angle_parameter(beta, 'beta')
        self._gamma = self._create_angle_parameter(gamma, 'gamma')
        atom_sites = [
            AtomSite(atom=site[0], fract_a=site[1], fract_b=site[2], fract_c=site[3], debye_temperature=site[4])
            for site in atom_site_list
        ]
        self._atom_sites = EasyList(
            *atom_sites,
            protected_types=AtomSite,
            unique_name=global_object.generate_unique_name(f'{self.unique_name}_atom_sites'),
        )
        self._atom_sites._default_unique_name = True  # This gets set to False by the super init

    def _standard_lattice(
        self, spacegroup_dataset
    ) -> tuple[float, float, float, float, float, float, list[tuple[Atom, float, float, float, float]]]:
        # Calculate the standard lattice parameters
        lattice_vectors = spacegroup_dataset.std_lattice
        length_a, length_b, length_c = np.linalg.norm(lattice_vectors, axis=1)
        alpha_rad = np.arccos(np.dot(lattice_vectors[1], lattice_vectors[2]) / (length_b * length_c))
        beta_rad = np.arccos(np.dot(lattice_vectors[0], lattice_vectors[2]) / (length_a * length_c))
        gamma_rad = np.arccos(np.dot(lattice_vectors[0], lattice_vectors[1]) / (length_a * length_b))
        alpha = round(np.degrees(alpha_rad), 10)
        beta = round(np.degrees(beta_rad), 10)
        gamma = round(np.degrees(gamma_rad), 10)
        # Calculate the standard atomic sites
        unique_species, _ = self._atom_site_labels()
        species_id = spacegroup_dataset.std_types
        atom_sites = []
        for i, label in enumerate(species_id):
            atom, debye_temperature = unique_species[label]
            xyz = spacegroup_dataset.std_positions[i]
            atom_sites.append((atom, xyz[0], xyz[1], xyz[2], debye_temperature))
        return round(length_a, 10), round(length_b, 10), round(length_c, 10), alpha, beta, gamma, atom_sites

    def get_all_variables(self) -> list[DescriptorBase]:
        """
        Get all ``Descriptors`` and ``Parameters`` in the lattice object.


        Notes
        -----
        Fittable [`Parameters`][easyscience.Parameter] is a subset of
        [`Descriptors`][easyscience.variable.descriptor_base.DescriptorBase] and are hence also included in the list.


        Returns
        -------
        list[DescriptorBase]
            A list of all [`Descriptors`][easyscience.variable.descriptor_base.DescriptorBase] contained in the [`Lattice`][..]
            object.
        """
        # Override to skip evaluating spacegroup property on call.
        vars = []
        for attr_name in dir(self):
            if attr_name.startswith('spacegroup'):
                continue
            attr = getattr(self, attr_name)
            if isinstance(attr, DescriptorBase):
                vars.append(attr)
            elif hasattr(attr, 'get_all_variables'):
                vars += attr.get_all_variables()
        return vars

    def get_all_parameters(self) -> list[Parameter]:
        """
        Get **all** ``Parameters`` in the lattice object.

        Returns
        -------
        list[Parameter]
            A list of all [`Parameters`][easyscience.Parameter] contained in the [`Lattice`][..] object.
        """
        return super().get_all_parameters()

    def get_fittable_parameters(self) -> list[Parameter]:
        """
        Get all **fittable** ``Parameters`` in the lattice object.

        In comparison to [`get_all_parameters`][..get_all_parameters], this method excludes _dependent_
        [`Parameters`][easyscience.Parameter].

        Returns
        -------
        list[Parameter]
            A list of all fittable [`Parameters`][easyscience.Parameter] contained in the [`Lattice`][..] object.
        """
        return super().get_fittable_parameters()

    def get_free_parameters(self) -> list[Parameter]:
        """
        Get all **free** ``Parameters`` in the lattice object.

        In comparison to [`get_fittable_parameters`][..get_fittable_parameters], this method also excludes currently _fixed_
        [`Parameters`][easyscience.Parameter].

        Returns
        -------
        list[Parameter]
            A list of all free [`Parameters`][easyscience.Parameter] contained in the [`Lattice`][..] object.
        """
        return super().get_free_parameters()

    def display(self):
        """
        Display a 3D visualization of the lattice.

        Atoms are represented as spheres, with their size and color corresponding to the element type.<br>
        Atoms on the unit cell boundaries are mirrored on the opposite sides of the unit cell.

        Bonds between atoms are shown as cylinders and are rendered only if the distance between them is within the atoms
        covalent radii sum plus a small 0.25 Å threshold **and** lie within the first coordination shell of both atoms.

        ???+ info "Controls"
            **Camera controls**

            - Left-click and drag to rotate the camera
            - Wheel-scroll to zoom in and out
            - Right-click and drag to pan the camera

            **Buttons**

            &ensp;<svg width='1.2em' height='1.2em' style='vertical-align: -0.25em' viewBox="0 0 24 24" fill="none"
              stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><rect x="3.5" y="4.5"
              width="17" height="15" rx="1.5"/><path d="M9.5 4.5V19.5M14.5 4.5V19.5"/></svg> /
            <svg width='1.2em' height='1.2em' style='vertical-align: -0.25em' viewBox="0 0 24 24" fill="none"
              stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><rect x="3.5" y="4.5"
              width="17" height="15" rx="1.5"/><path d="M9 4.5 11 19.5M15 4.5 13 19.5"/></svg>
            &ensp;&thinsp; Change camera perspective between parallel and orthographic view <br>
            &ensp;<b style="color: #DC2828">a</b> / <b style="color: #28B428">b</b> / <b style="color: #2850DC">c</b>
            &nbsp;&thinsp; Change camera view to view along the corresponding axis <br>
            &ensp;&emsp;<svg width='1.2em' height='1.2em' style='vertical-align: -0.25em' viewBox="0 0 24 24" fill="none"
              stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
              <path d="M3 11 12 3l9 8"/><path d="M5 9.5V20h5v-6h4v6h5V9.5"/></svg>
            &ensp;&emsp; Reset camera view to the default orientation <br>
            &ensp;&emsp;<svg width='1.2em' height='1.2em' style='vertical-align: -0.25em' viewBox="0 0 24 24" fill="none"
              stroke="currentColor" stroke-width="1.7" stroke-linecap="round"><path d="M11.8 12.2 14 10M12.9 16.1l1.8.4"/>
              <circle cx="9" cy="15" r="4.2" fill="currentColor" stroke="none"/><circle cx="16" cy="8" r="3"
              fill="currentColor" stroke="none"/><circle cx="17" cy="17" r="2.6" fill="currentColor" stroke="none"/></svg>
            &ensp;&emsp; Toggle visibility of atoms <br>
            &ensp;&emsp;<svg width='1.2em' height='1.2em' style='vertical-align: -0.25em' viewBox="0 0 24 24" fill="none"
              stroke="currentColor" stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round"><rect x="3.5" y="5"
              width="17" height="14" rx="2"/><path d="M9 15.5 12 8.5l3 7M10.1 13.2h3.8"/></svg>
            &ensp;&emsp; Toggle visibility of atomic labels <br>
            &ensp;&emsp;<svg width='1.2em' height='1.2em' style='vertical-align: -0.25em' viewBox="0 0 24 24"><line x1="8"
              y1="16" x2="16" y2="8" stroke="currentColor" stroke-width="2.4" stroke-linecap="round"/><circle cx="6.7"
              cy="17.3" r="3.1" fill="currentColor"/><circle cx="17.3" cy="6.7" r="3.1" fill="currentColor"/></svg>
            &ensp;&emsp; Toggle visibility of chemical bonds <br>
            &ensp;&emsp;<svg width='1.2em' height='1.2em' style='vertical-align: -0.25em' viewBox="0 0 24 24" fill="none"
              stroke="currentColor" stroke-width="1.7" stroke-linejoin="round" stroke-linecap="round">
              <path d="M12 2.5 20 7v9l-8 4.5L4 16V7Z"/><path d="M4 7l8 4.5L20 7M12 11.5v9"/></svg>
            &ensp;&emsp; Toggle visibility of the unit cell boundaries <br>
            &ensp;&emsp;<svg width='1.2em' height='1.2em' style='vertical-align: -0.25em' viewBox="0 0 24 24" fill="none"
              stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">
              <path d="M5 19V6M5 19h13M5 19l7-7"/><path d="M5 6 3.3 8.2M5 6l1.7 2.2M18 19l-2.2-1.4M18 19l-2.2 1.4"/></svg>
            &ensp;&emsp; Toggle visibility of the lattice vectors <br>
            &ensp;&emsp;<svg width='1.2em' height='1.2em' style='vertical-align: -0.25em' viewBox="0 0 24 24" fill="none"
              stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
              <path d="M4 8h3l1.5-2h7L17 8h3a1 1 0 0 1 1 1v9a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V9a1 1 0 0 1 1-1Z"/><circle cx="12"
              cy="13" r="3.4"/></svg>
            &ensp;&emsp; Save the current view of the lattice as a PNG


        ```python exec="true"
        from easyimaging.sample_model import Atoms
        from easyimaging.sample_model.crystals import body_centered_cubic

        lattice = body_centered_cubic(
            length_a=2.87,
            atom=Atoms.Fe,
            debye_temperature=400.0,
        )
        view = lattice.display()._repr_html_()
        print(
            '<div style="display: flex; width: fit-content; margin:0 auto; '
            f'border: .05rem solid var(--md-typeset-table-color); border-radius: .1rem">{view}</div>'
        )
        ```

        Raises
        ------
        LatticeError
            If the lattice contains *no* atomic sites.<br>
            If the lattice structure is *invalid* and therefore cannot be displayed.

        Warns
        -----
        LatticeWarning
            If the `Lattice` is a *valid* crystallographic lattice, but has *non*-standard atomic positions for its spacegroup.
            <br>
            If the `Lattice` is a *valid* crystallographic lattice, but has *non*-standard lattice vectors for its spacegroup.
            <br>
            If the `Lattice` is a *valid* crystallographic lattice, but has a different amount of atomic sites than its
            standard representation for it spacegroup.<br>
            See [`standardize_lattice`][..standardize_lattice].
        """
        self._validate_lattice()
        return plot_lattice(self)

    def _validate_length(self, value: numbers.Real, axis: str):
        if not isinstance(value, numbers.Real) or isinstance(value, bool):
            raise TypeError(f'Lattice length_{axis} must be a numeric value. Got {type(value).__name__}')
        if not (value > INFINITESIMAL) or not math.isfinite(value):
            raise ValueError(f'Lattice length_{axis} must be positive and finite.')

    def _validate_angle(self, value: numbers.Real, name: str):
        if not isinstance(value, numbers.Real) or isinstance(value, bool):
            raise TypeError(f'Lattice angle {name} must be a numeric value. Got {type(value).__name__}')
        if not (INFINITESIMAL < value < 180 - INFINITESIMAL):  # Also takes care of NaNs and Infs
            raise ValueError(f'Lattice angle {name} must be between 0 and 180 degrees.')

    def _create_length_parameter(self, length_value: numbers.Real, axis: str) -> Parameter:
        unique_name = global_object.generate_unique_name(f'{self.unique_name}_length_{axis}')
        parameter = Parameter(value=length_value, unit='angstrom', min=INFINITESIMAL, fixed=True, unique_name=unique_name)
        parameter._default_unique_name = True  # This gets set to False by the super init
        return parameter

    def _create_angle_parameter(self, angle_value: numbers.Real, name: str) -> Parameter:
        unique_name = global_object.generate_unique_name(f'{self.unique_name}_angle_{name}')
        parameter = Parameter(
            value=angle_value,
            unit='deg',
            min=INFINITESIMAL,
            max=180.0 - INFINITESIMAL,
            fixed=True,
            unique_name=unique_name,
        )
        parameter._default_unique_name = True  # This gets set to False by the super init
        return parameter

    def _atom_site_labels(self) -> tuple[dict[tuple[Atom, float], int], list[int]]:
        unique_species = {}
        species_id = []
        for i, site in enumerate(self.atom_sites):
            key = (site.atom, round(site.debye_temperature.full_value.to(unit='K').value, 6))
            if key not in unique_species:
                unique_species[key] = i
                species_id.append(i)
            else:
                species_id.append(unique_species[key])
        reverse_unique_species = {v: k for k, v in unique_species.items()}
        return reverse_unique_species, species_id

    def _validate_lattice(self) -> SpglibDataset:
        if len(self.atom_sites) == 0:
            raise LatticeError('Lattice must have at least one atom site to be a valid crystal structure.')

        positions = [[site.fract_a.value, site.fract_b.value, site.fract_c.value] for site in self.atom_sites]
        _, identifying_labels = self._atom_site_labels()
        try:
            spacegroup_dataset = spglib.spg.get_symmetry_dataset(
                [self.lattice_vectors, positions, identifying_labels],
                symprec=SYMMETRY_TOLERANCE,  # NCrystal tolerance
            )
            if spacegroup_dataset is None:  # Remove when we can enforce spglib >= 3.0
                raise SpglibError(spglib.error.get_error_message())
        except SpglibError as e:
            raise LatticeError(
                'Invalid lattice structure. Check your lattice parameters, angles and atom sites.\n'
                'More information may be provided by the spglib error message above.'
            ) from e

        origin_shift = (spacegroup_dataset.origin_shift + 0.5) % 1.0 - 0.5  # Wrap into [-0.5, 0.5) range
        if not np.linalg.norm(origin_shift) < SYMMETRY_TOLERANCE:
            warnings.warn(
                'Atom site positions do not match the standardized positions for this '
                "lattice's spacegroup. The `Lattice` cannot currently be used for calculations.\n"
                'The atom site positions can be standardized with the `standardize_lattice` method.',
                LatticeWarning,
            )
        if len(spacegroup_dataset.std_types) != len(self.atom_sites):
            warnings.warn(
                'The lattice contains a different number of atoms than the standard unit cell for '
                "this lattice's spacegroup. The `Lattice` cannot currently be used for calculations.\n"
                'The atom sites can be standardized with the `standardize_lattice` method.',
                LatticeWarning,
            )
        if not np.allclose(spacegroup_dataset.std_lattice, np.array(self.lattice_vectors), rtol=0, atol=1e-12):
            warnings.warn(
                'The lattice vectors do not match the standardized lattice vectors for this '
                "lattice's spacegroup. The `Lattice` cannot currently be used for calculations.\n"
                'The lattice vectors can be standardized with the `standardize_lattice` method.',
                LatticeWarning,
            )
        return spacegroup_dataset

    def to_dict(self, skip: list[str] | None = None) -> dict[str, Any]:
        """Convert the lattice object to a dictionary representation.

        Used for saving the [Lattice][..] to file.

        Parameters
        ----------
        skip : list[str] | None
            A list of attribute names to exclude from the output dictionary.

        Returns
        -------
        dict[str, Any]
            A dictionary representation of the [Lattice][..] object.

        Notes
        -----
        A [unique_name][..unique_name] that was generated automatically is not
        written to the dictionary; only an explicitly supplied one is, so that a
        deserialized object gets a fresh name instead of clashing with an existing one.
        Likewise [display_name][..display_name] is omitted when it has not been set.
        """
        out_dict = super().to_dict(skip=skip)
        angle_lock = getattr(self, '_angle_lock', None)
        if angle_lock is not None:
            out_dict['angle_lock'] = angle_lock.to_dict(skip=skip)
        return out_dict

    @classmethod
    def from_dict(cls, obj_dict: dict) -> Lattice:
        """Recreate the lattice object from its dictionary representation created with the [to_dict][to_dict] method.

        Parameters
        ----------
        obj_dict : dict
            A dictionary representation of the [Lattice][..] object.

        Returns
        -------
        Lattice
            An instance of the [Lattice][..] object recreated from the dictionary.

        Raises
        ------
        TypeError
            If the input is not a dictionary.
        ValueError
            If the dictionary does not represent a serialized [Lattice][..] object.
        """

        if not isinstance(obj_dict, dict):
            raise TypeError(f'Expected a dictionary. Got {type(obj_dict).__name__}')
        temp_obj_dict = dict(obj_dict)  # Don't modify the original dictionary
        angle_lock_dict = temp_obj_dict.pop('angle_lock', None)
        instance = super().from_dict(temp_obj_dict)
        if angle_lock_dict is not None:
            instance._angle_lock = Parameter.from_dict(angle_lock_dict)
        return instance

    def __copy__(self) -> Lattice:
        """Create a deep copy of the lattice object.

        Notes
        -----
        This uses the [to_dict][to_dict] and [from_dict][from_dict] methods to create the deep copy.

        Returns
        -------
        Lattice
            A deep copy of the lattice object.
        """
        return super().__copy__()
