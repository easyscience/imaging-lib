# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import numbers
import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING
from typing import Any

import numpy as np
import scipp as sc
from easyscience.base_classes import ModelBase
from scipp import UnitError

from easyimaging.utils.jupyter_notebook_utilities import _is_notebook

from .calculators import NCrystalCalculator
from .lattice import Lattice
from .lattice import LatticeWarning
from .sample_properties import SampleProperties

if TYPE_CHECKING:
    from easyscience import Parameter
    from easyscience.variable import DescriptorBase
    from plopp.core.typing import FigureLike

MIN_WAVELENGTH = 2.1e-3  # NCrystal has a minimum d-cutoff of 1e-3, so this is the lowest sensible wavelength in Å.


class SampleModel(ModelBase):
    """The [`SampleModel`][.] class is the *main* model class of `EasyImaging`, containing a **full** description of the sample
    to be modelled. This includes both the *crystallographic* and *macroscopic* properties of the sample.

    Besides being a container for the various model components, the `SampleModel` is also responsible for **interfacing**
    `EasyImaging` with its backend calculator, [`NCrystal`](https://github.com/mctools/ncrystal/wiki), to calculate neutron
    *Bragg-edge* transmission spectra for the modelled sample.

    To learn how to *create* and *use* a [`SampleModel`][.], see the tutorial:
    [The **SampleModel** class](../../../tutorials/sample_model).
    """

    def __init__(
        self,
        lattice: Lattice,
        sample_properties: SampleProperties,
        unique_name: str | None = None,
        display_name: str | None = None,
    ):
        """Initialize the sample model with a lattice and sample properties.

        Parameters
        ----------
        lattice : Lattice
            A valid crystallographic lattice model of the sample.
        sample_properties : SampleProperties
            The macroscopic properties of the sample.
        unique_name : str | None
            A unique identifier for the `SampleModel`. Defaults to ``'SampleModel'`` appended by a unique integer.
        display_name : str | None
            A prettily formatted name for the `SampleModel`. Defaults to [`unique_name`][..unique_name] if not provided.

        Raises
        ------
        TypeError
            If ``lattice`` is not an instance of [`Lattice`][....Lattice].<br>
            If ``sample_properties`` is not an instance of [`SampleProperties`][....SampleProperties].
        """
        if not isinstance(lattice, Lattice):
            raise TypeError('lattice must be an instance of Lattice')
        if not isinstance(sample_properties, SampleProperties):
            raise TypeError('sample_properties must be an instance of SampleProperties')
        super().__init__(unique_name=unique_name, display_name=display_name)
        self._lattice = lattice
        self._sample_properties = sample_properties
        self._fitting = False

    @property
    def lattice(self) -> Lattice:
        """The crystallographic lattice of the sample model.

        Parameters
        ----------
        lattice : Lattice
            A valid crystallographic lattice model of the sample.

        Returns
        -------
        Lattice
            The crystallographic lattice of the sample model.

        Raises
        ------
        TypeError
            If ``lattice`` is not an instance of [`Lattice`][....Lattice].
        """
        return self._lattice

    @lattice.setter
    def lattice(self, lattice: Lattice):
        # Setters have no docstrings. They should be written in the getter docstring instead.
        if not isinstance(lattice, Lattice):
            raise TypeError('lattice must be an instance of Lattice')
        self._lattice = lattice

    @property
    def sample_properties(self) -> SampleProperties:
        """The macroscopic sample properties of the sample model.

        Parameters
        ----------
        sample_properties : SampleProperties
            The macroscopic sample properties of the sample model.

        Returns
        -------
        SampleProperties
            The macroscopic sample properties of the sample model.

        Raises
        ------
        TypeError
            If ``sample_properties`` is not an instance of [`SampleProperties`][....SampleProperties].
        """
        return self._sample_properties

    @sample_properties.setter
    def sample_properties(self, sample_properties: SampleProperties):
        # Setters have no docstrings. They should be written in the getter docstring instead.
        if not isinstance(sample_properties, SampleProperties):
            raise TypeError('sample_properties must be an instance of SampleProperties')
        self._sample_properties = sample_properties

    @property
    def unique_name(self) -> str:
        """
        The unique identifier of the sample model object.

        Parameters
        ----------
        value : str
            The new unique name for the [sample model][..] object.

        Returns
        -------
        str
            The current unique name of the [sample model][..].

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
        super(SampleModel, type(self)).unique_name.fset(self, value)

    @property
    def display_name(self) -> str:
        """
        The pretty display name of the sample model object.

        This name is used when the object is displayed in user interfaces and reports.

        Parameters
        ----------
        value : str | None
            The new display name for the [sample model][..] object.

        Returns
        -------
        str
            The current display name of the [sample model][..].

        Raises
        ------
        TypeError
            If ``value`` is not a string or ``None``.

        Notes
        -----
        If it has not been set, the [unique name][..unique_name] of the [sample model][..] object
        will be used as its display name.
        """
        return super().display_name

    @display_name.setter
    # Setters have no docstrings. They should be written in the getter docstring instead.
    def display_name(self, value: str):
        super(SampleModel, type(self)).display_name.fset(self, value)

    def get_all_variables(self) -> list[DescriptorBase]:
        """
        Get all ``Descriptors`` and ``Parameters`` in the sample model.


        Notes
        -----
        Fittable [`Parameters`][easyscience.Parameter] is a subset of
        [`Descriptors`][easyscience.variable.descriptor_base.DescriptorBase] and are hence also included in the list.


        Returns
        -------
        list[DescriptorBase]
            A list of all [`Descriptors`][easyscience.variable.descriptor_base.DescriptorBase] contained in the
            [`SampleModel`][..] object.
        """
        return super().get_all_variables()

    def get_all_parameters(self) -> list[Parameter]:
        """
        Get **all** ``Parameters`` in the sample model.

        Returns
        -------
        list[Parameter]
            A list of all [`Parameters`][easyscience.Parameter] contained in the [`SampleModel`][..] object.
        """
        return super().get_all_parameters()

    def get_fittable_parameters(self) -> list[Parameter]:
        """
        Get all **fittable** ``Parameters`` in the sample model.

        In comparison to [`get_all_parameters`][..get_all_parameters], this method excludes _dependent_
        [`Parameters`][easyscience.Parameter].

        Returns
        -------
        list[Parameter]
            A list of all fittable [`Parameters`][easyscience.Parameter] contained in the [`SampleModel`][..] object.
        """
        return super().get_fittable_parameters()

    def get_free_parameters(self) -> list[Parameter]:
        """
        Get all **free** ``Parameters`` in the sample model.

        In comparison to [`get_fittable_parameters`][..get_fittable_parameters], this method also excludes currently _fixed_
        [`Parameters`][easyscience.Parameter].

        Returns
        -------
        list[Parameter]
            A list of all free [`Parameters`][easyscience.Parameter] contained in the [`SampleModel`][..] object.
        """
        return super().get_free_parameters()

    def display(self):
        """
        Display a 3D visualization of the `SampleModel`s associated `lattice`.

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
            If the `lattice` of the `SampleModel` contains *no* atomic sites.<br>
            If the `lattice` of the `SampleModel` is structurally *invalid* and the space group cannot be determined.

        Warns
        -----
        LatticeWarning
            If the `lattice` of the `SampleModel` is a *valid* crystallographic lattice, but has *non*-standard atomic
            positions for its spacegroup.<br>
            If the `lattice` of the `SampleModel` is a *valid* crystallographic lattice, but has *non*-standard lattice vectors
            for its spacegroup.<br>
            If the `lattice` of the `SampleModel` is a *valid* crystallographic lattice, but has a different amount of atomic
            sites than its standard representation for its spacegroup.<br>
            See [`standardize_lattice`][....Lattice.standardize_lattice].
        """
        return self.lattice.display()

    def spectrum(self, wavelengths: numbers.Real | np.ndarray | Sequence[numbers.Real] | sc.Variable) -> sc.DataArray:
        r"""
        Calculate the **transmission** spectrum of the sample for the given wavelengths.

        The transmission spectrum is calculated with *Beer-Lambert's law*:

        $$
        \begin{equation}
        T(\lambda) = \exp\left(-n \cdot \left[\sigma_\text{sca}(\lambda) + \sigma_\text{abs}(\lambda)\right] \cdot d\right)
        \label{eq:transmission}
        \end{equation}
        $$

        Where $T(\lambda)$ in Eq. \eqref{eq:transmission} is the transmission at wavelength $\lambda$, $n$ is the
        density of atomic sites, $\sigma_\text{sca}(\lambda)$ is the *scattering* cross-section, $\sigma_\text{abs}(\lambda)$
        is the *absorption* cross-section, and $d$ is the thickness of the sample in the *optical axis*. <br>
        The **cross-sections** and the **density** are calculated with `NCrystal`, using the crystallographic `lattice` of the
        [SampleModel][..]. Only *hkl*-planes which contribute to the scattering, at the supplied wavelengths, are considered.

        If the wavelengths are provided as a [`sc.Variable` array][sc.array], it **must** have units of length.<br>
        If a *single* value, a `np.ndarray` or a list/tuple of values is provided, the wavelengths will be **assumed** to be in
        units of Å.

        The **minimum** *allowed* wavelength is 2.1e-3 Å.

        Info
        -------
        This method **only** calculates the *hkl*-planes neccesary to *accurately* determine the transmission spectrum.<br>
        This calculation blows up at **small** wavelengths, so to *speed up* calculations, **avoid** supplying unnecessarily
        *low* wavelengths.

        Warning
        -------
        If the `lattice` of the `SampleModel` is **not** standardized for its spacegroup, a *temporary* standardized version of
        it is used internally for the calculation, rather than the defined `lattice`. To ensure that the provided `lattice` is
        used as-is, standardize it for its spacegroup beforehand using the
        [`standardize_lattice`][....Lattice.standardize_lattice] method.

        Parameters
        ----------
        wavelengths : np.ndarray[float | int] | Sequence[float | int] | sc.Variable[float | int] | float | int
            The wavelengths at which to calculate the transmission spectrum.

        Returns
        -------
        sc.DataArray
            The calculated transmission for each wavelength.

        Raises
        ------
        UnitError
            If a [`sc.Variable` array][sc.array] `wavelengths` does not have units of length.
        TypeError
            If `wavelengths` is not a `np.ndarray`, a `sc.Variable` array, a `Sequence` of values, or a single real number.<br>
            If `wavelengths` is an array or sequence with elements of an invalid dtype (not real numbers).
        ValueError
            If `wavelengths` is not one-dimensional or a single value.<br>
            If `wavelengths` contains non-finite numbers.<br>
            If `wavelengths` contains values smaller than 2.1e-3 Å.<br>
            If `wavelengths` is an empty `np.ndarray`, `sc.Variable` array or a `Sequence`.
        LatticeError
            If the `lattice` of the `SampleModel` contains *no* atomic sites.<br>
            If the `lattice` of the `SampleModel` is structurally *invalid* and the space group cannot be determined.

        Warns
        -----
        LatticeWarning
            If the `lattice` of the `SampleModel` is a *valid* crystallographic lattice, but is **not** the standard
            representation for its spacegroup.<br>
            See [`standardize_lattice`][....Lattice.standardize_lattice].
        """
        if isinstance(wavelengths, np.ndarray):
            internal_wavelengths = wavelengths
        elif isinstance(wavelengths, sc.Variable):
            try:
                internal_wavelengths = wavelengths.to(unit='angstrom').values
            except UnitError as e:
                raise UnitError('"wavelengths" must have units of length') from e
        elif isinstance(wavelengths, Sequence) and not isinstance(wavelengths, str):
            internal_wavelengths = np.array(wavelengths)
        elif isinstance(wavelengths, numbers.Real) and not isinstance(wavelengths, bool):
            internal_wavelengths = np.array(wavelengths)
        else:
            raise TypeError('wavelengths must be a np.ndarray, a sc.Variable array, a Sequence of values, or a real number')
        internal_wavelengths = np.atleast_1d(internal_wavelengths)
        # Skip validation checks if we are in fitting mode
        if not self._fitting:
            if internal_wavelengths.ndim > 1:
                raise ValueError('wavelengths must be a one-dimensional array or a single value')
            if not np.isdtype(internal_wavelengths.dtype, ('real floating', 'integral')):
                raise TypeError('wavelengths must be of a numeric type')
            if len(internal_wavelengths) == 0:
                raise ValueError('wavelengths must not be empty')
            if np.any(np.logical_not(np.isfinite(internal_wavelengths))):
                raise ValueError('wavelengths must not contain NaN or infinite values')
            if np.min(internal_wavelengths) < MIN_WAVELENGTH:
                raise ValueError(f'wavelengths must be greater than {MIN_WAVELENGTH} Å')
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always', category=LatticeWarning)
                self.lattice._validate_lattice()
            lattice_messages = [str(warning.message) for warning in caught if issubclass(warning.category, LatticeWarning)]
            if lattice_messages:
                warnings.warn(
                    'The `Lattice` is not standardized for its spacegroup and will be standardized internally for the '
                    'calculation:\n' + '\n'.join(lattice_messages),
                    LatticeWarning,
                )
        self.calculator = NCrystalCalculator(lattice=self.lattice, sample_properties=self.sample_properties)
        calculated_spectrum = sc.array(dims=['t'], values=self.calculator.calculate(internal_wavelengths))
        wavelengths_coord = sc.array(dims=['t'], values=internal_wavelengths, unit='angstrom')
        return sc.DataArray(data=calculated_spectrum, coords={'wavelength': wavelengths_coord})

    def plot(
        self, wavelengths: np.ndarray | Sequence[numbers.Real] | sc.Variable | None = None, **kwargs
    ) -> None | FigureLike:
        """
        Plot the **transmission** spectrum of the sample.

        If the wavelengths are provided as a [`sc.Variable` array][sc.array], it **must** have units of length.<br>
        If a `np.ndarray` or a list/tuple of values is provided, the wavelengths will be **assumed** to be in
        units of Å. <br>
        If **no** wavelengths are provided, a *default* range from 0.5 Å to 8 Å will be used.

        This method uses the [`spectrum`][..spectrum] method to obtain the transmission spectrum of the sample and the
        [`plopp`](https://scipp.github.io/plopp/plotting/line-plot.html) library for plotting it.

        To **customize** the plot appearance, additional *optional* keyword arguments can be passed to the underlying `plopp`
        plotting function.
        See [plopp.plot][] for *which* keyword arguments are available and *how* to use them.

        Parameters
        ----------
        wavelengths : np.ndarray[float | int] | Sequence[float | int] | sc.Variable[float | int] | float | int | None
            The wavelengths at which to plot the transmission spectrum.
        **kwargs : dict
            Additional keyword arguments to pass to the plotting function.<br>
            See [plopp.plot][] for options.

        Raises
        ------
        UnitError
            If a [`sc.Variable` array][sc.array] `wavelengths` does not have units of length.
        TypeError
            If `wavelengths` is not a `np.ndarray`, a `sc.Variable` array, a `Sequence` of values, or a single real number.<br>
            If `wavelengths` is an array or sequence with elements of an invalid dtype (not real numbers).
        ValueError
            If `wavelengths` is not one-dimensional or a single value.<br>
            If `wavelengths` contains non-finite numbers.<br>
            If `wavelengths` contains values smaller than 2.1e-3 Å.<br>
            If `wavelengths` is an empty `np.ndarray`, `sc.Variable` array or a `Sequence`.
        LatticeError
            If the `lattice` of the `SampleModel` contains *no* atomic sites.<br>
            If the `lattice` of the `SampleModel` is structurally *invalid* and the space group cannot be determined.

        Warns
        -----
        LatticeWarning
            If the `lattice` of the `SampleModel` is a *valid* crystallographic lattice, but is **not** the standard
            representation for its spacegroup.<br>
            See [`standardize_lattice`][....Lattice.standardize_lattice].
        """
        if wavelengths is None:
            wavelengths = np.linspace(0.5, 8, 401)
        spectrum_data = self.spectrum(wavelengths)

        plot_kwargs_defaults = {
            'title': self.display_name + ' - Transmission spectrum',
            'xlabel': f'Wavelength [{spectrum_data.coords["wavelength"].unit}]',
            'ylabel': 'Transmission',
            'ymin': 0.0,
            'ymax': min(1.1, float(spectrum_data.max().value * 1.1)),
            'coords': ['wavelength'],
            'linestyle': 'solid',
            'marker': None,
        }
        # Overwrite defaults with any user-provided kwargs
        plot_kwargs_defaults.update(kwargs)

        if _is_notebook():
            return spectrum_data.plot(**plot_kwargs_defaults)
        else:
            plot = spectrum_data.plot(**plot_kwargs_defaults)
            plot.show()

    def to_dict(self, skip: list[str] | None = None) -> dict[str, Any]:
        """Convert the sample model to a dictionary representation.

        Used for saving the [SampleModel][..] to file.

        Parameters
        ----------
        skip : list[str] | None
            A list of attribute names to exclude from the output dictionary.

        Returns
        -------
        dict[str, Any]
            A dictionary representation of the [SampleModel][..] object.

        Notes
        -----
        A [unique_name][..unique_name] that was generated automatically is not
        written to the dictionary; only an explicitly supplied one is, so that a
        deserialized object gets a fresh name instead of clashing with an existing one.
        Likewise [display_name][..display_name] is omitted when it has not been set.
        """
        return super().to_dict(skip=skip)

    @classmethod
    def from_dict(cls, obj_dict: dict) -> SampleModel:
        """Recreate the sample model object from its dictionary representation created with the [to_dict][to_dict] method.

        Parameters
        ----------
        obj_dict : dict
            A dictionary representation of the [SampleModel][..] object.

        Returns
        -------
        SampleModel
            An instance of the [SampleModel][..] object recreated from the dictionary.

        Raises
        ------
        TypeError
            If the input is not a dictionary.
        ValueError
            If the dictionary does not represent a serialized [SampleModel][..] object.
        """
        return super().from_dict(obj_dict)

    def __copy__(self) -> SampleModel:
        """Create a deep copy of the sample model object.

        Notes
        -----
        This uses the [to_dict][to_dict] and [from_dict][from_dict] methods to create the deep copy.

        Returns
        -------
        SampleModel
            A deep copy of the sample model object.
        """
        return super().__copy__()

    def __repr__(self):
        """Return a string representation of the sample model object.

        Returns
        -------
        str
            A human-readable summary including the unique name and display name.
        """
        return (
            f"SampleModel: '{self.display_name}' with the crystallographic `lattice`:\n\n'"
            f'{self.lattice.__repr__()}\n\n'
            "And the `sample_properties`:\n\n'"
            f'{self.sample_properties.__repr__()}'
        )
