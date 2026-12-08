# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

from dataclasses import dataclass
from enum import Enum


@dataclass(frozen=True)
class Atom:
    """A dataclass representing a known atomic species, identified by its element symbol and an optional isotope
    mass number.

    This is the base class of the [`Atoms`][..Atoms] enumeration, where each member is an [`Atom`][.] instance.

    Attributes
    ----------
    element : str
        The chemical element symbol, e.g. ``'Mg'``.
    isotope : int | None
        The isotope mass number, e.g. ``56`` for iron-56. ``None`` indicates the naturally occurring
        (isotopically unspecified) abundance of the element.
    enum_id : int
        A unique numeric identifier for the atomic species.
    """

    element: str
    isotope: int | None
    enum_id: int


class Atoms(Atom, Enum):
    """An enumeration of known atomic species, each member being an [`Atom`][..Atom] instance with its ``element``,
    ``isotope``, and ``enum_id`` attributes.

    Members are named after their element symbol for the naturally occurring abundance, e.g. ``Atoms.Fe``, and
    after their element symbol followed by the isotope mass number for a specific isotope, e.g. ``Atoms.Fe56``.

    Example
    -------
    ```python
    from easyimaging.sample_model import Atoms

    natural_iron = Atoms.Fe
    iron_56 = Atoms.Fe56
    iron_56_by_name = Atoms['Fe56']

    print(natural_iron.element, natural_iron.isotope)  # 'Fe' None
    print(iron_56.element, iron_56.isotope)  # 'Fe' 56
    print(iron_56 in Atoms)  # True
    ```
    """

    H = 'H', None, 101
    H1 = 'H', 1, 102
    H2 = 'H', 2, 103
    H3 = 'H', 3, 104
    He = 'He', None, 201
    He3 = 'He', 3, 202
    He4 = 'He', 4, 203
    Li = 'Li', None, 301
    Li6 = 'Li', 6, 302
    Li7 = 'Li', 7, 303
    Be = 'Be', None, 401
    Be9 = 'Be', 9, 402
    B = 'B', None, 501
    B10 = 'B', 10, 502
    B11 = 'B', 11, 503
    C = 'C', None, 601
    C12 = 'C', 12, 602
    C13 = 'C', 13, 603
    N = 'N', None, 701
    N14 = 'N', 14, 702
    N15 = 'N', 15, 703
    O = 'O', None, 801  # noqa: E741
    O16 = 'O', 16, 802
    O17 = 'O', 17, 803
    O18 = 'O', 18, 804
    F = 'F', None, 901
    F19 = 'F', 19, 902
    Ne = 'Ne', None, 1001
    Ne20 = 'Ne', 20, 1002
    Ne21 = 'Ne', 21, 1003
    Ne22 = 'Ne', 22, 1004
    Na = 'Na', None, 1101
    Na23 = 'Na', 23, 1102
    Mg = 'Mg', None, 1201
    Mg24 = 'Mg', 24, 1202
    Mg25 = 'Mg', 25, 1203
    Mg26 = 'Mg', 26, 1204
    Al = 'Al', None, 1301
    Al27 = 'Al', 27, 1302
    Si = 'Si', None, 1401
    Si28 = 'Si', 28, 1402
    Si29 = 'Si', 29, 1403
    Si30 = 'Si', 30, 1404
    P = 'P', None, 1501
    P31 = 'P', 31, 1502
    S = 'S', None, 1601
    S32 = 'S', 32, 1602
    S33 = 'S', 33, 1603
    S34 = 'S', 34, 1604
    S36 = 'S', 36, 1605
    Cl = 'Cl', None, 1701
    Cl35 = 'Cl', 35, 1702
    Cl37 = 'Cl', 37, 1703
    Ar = 'Ar', None, 1801
    Ar36 = 'Ar', 36, 1802
    Ar38 = 'Ar', 38, 1803
    Ar40 = 'Ar', 40, 1804
    K = 'K', None, 1901
    K39 = 'K', 39, 1902
    K40 = 'K', 40, 1903
    K41 = 'K', 41, 1904
    Ca = 'Ca', None, 2001
    Ca40 = 'Ca', 40, 2002
    Ca42 = 'Ca', 42, 2003
    Ca43 = 'Ca', 43, 2004
    Ca44 = 'Ca', 44, 2005
    Ca46 = 'Ca', 46, 2006
    Ca48 = 'Ca', 48, 2007
    Sc = 'Sc', None, 2101
    Sc45 = 'Sc', 45, 2102
    Ti = 'Ti', None, 2201
    Ti46 = 'Ti', 46, 2202
    Ti47 = 'Ti', 47, 2203
    Ti48 = 'Ti', 48, 2204
    Ti49 = 'Ti', 49, 2205
    Ti50 = 'Ti', 50, 2206
    V = 'V', None, 2301
    V50 = 'V', 50, 2302
    V51 = 'V', 51, 2303
    Cr = 'Cr', None, 2401
    Cr50 = 'Cr', 50, 2402
    Cr52 = 'Cr', 52, 2403
    Cr53 = 'Cr', 53, 2404
    Cr54 = 'Cr', 54, 2405
    Mn = 'Mn', None, 2501
    Mn55 = 'Mn', 55, 2502
    Fe = 'Fe', None, 2601
    Fe54 = 'Fe', 54, 2602
    Fe56 = 'Fe', 56, 2603
    Fe57 = 'Fe', 57, 2604
    Fe58 = 'Fe', 58, 2605
    Co = 'Co', None, 2701
    Co59 = 'Co', 59, 2702
    Ni = 'Ni', None, 2801
    Ni58 = 'Ni', 58, 2802
    Ni60 = 'Ni', 60, 2803
    Ni61 = 'Ni', 61, 2804
    Ni62 = 'Ni', 62, 2805
    Ni64 = 'Ni', 64, 2806
    Cu = 'Cu', None, 2901
    Cu63 = 'Cu', 63, 2902
    Cu65 = 'Cu', 65, 2903
    Zn = 'Zn', None, 3001
    Zn64 = 'Zn', 64, 3002
    Zn66 = 'Zn', 66, 3003
    Zn67 = 'Zn', 67, 3004
    Zn68 = 'Zn', 68, 3005
    Zn70 = 'Zn', 70, 3006
    Ga = 'Ga', None, 3101
    Ga69 = 'Ga', 69, 3102
    Ga71 = 'Ga', 71, 3103
    Ge = 'Ge', None, 3201
    Ge70 = 'Ge', 70, 3202
    Ge72 = 'Ge', 72, 3203
    Ge73 = 'Ge', 73, 3204
    Ge74 = 'Ge', 74, 3205
    Ge76 = 'Ge', 76, 3206
    As = 'As', None, 3301
    As75 = 'As', 75, 3302
    Se = 'Se', None, 3401
    Se74 = 'Se', 74, 3402
    Se76 = 'Se', 76, 3403
    Se77 = 'Se', 77, 3404
    Se78 = 'Se', 78, 3405
    Se80 = 'Se', 80, 3406
    Se82 = 'Se', 82, 3407
    Br = 'Br', None, 3501
    Br79 = 'Br', 79, 3502
    Br81 = 'Br', 81, 3503
    Kr = 'Kr', None, 3601
    Kr86 = 'Kr', 86, 3602
    Rb = 'Rb', None, 3701
    Rb85 = 'Rb', 85, 3702
    Rb87 = 'Rb', 87, 3703
    Sr = 'Sr', None, 3801
    Sr84 = 'Sr', 84, 3802
    Sr86 = 'Sr', 86, 3803
    Sr87 = 'Sr', 87, 3804
    Sr88 = 'Sr', 88, 3805
    Y = 'Y', None, 3901
    Y89 = 'Y', 89, 3902
    Zr = 'Zr', None, 4001
    Zr90 = 'Zr', 90, 4002
    Zr91 = 'Zr', 91, 4003
    Zr92 = 'Zr', 92, 4004
    Zr94 = 'Zr', 94, 4005
    Zr96 = 'Zr', 96, 4006
    Nb = 'Nb', None, 4101
    Nb93 = 'Nb', 93, 4102
    Mo = 'Mo', None, 4201
    Mo92 = 'Mo', 92, 4202
    Mo94 = 'Mo', 94, 4203
    Mo95 = 'Mo', 95, 4204
    Mo96 = 'Mo', 96, 4205
    Mo97 = 'Mo', 97, 4206
    Mo98 = 'Mo', 98, 4207
    Mo100 = 'Mo', 100, 4208
    Tc = 'Tc', None, 4301
    Ru = 'Ru', None, 4401
    Rh = 'Rh', None, 4501
    Rh103 = 'Rh', 103, 4502
    Pd = 'Pd', None, 4601
    Pd102 = 'Pd', 102, 4602
    Pd104 = 'Pd', 104, 4603
    Pd105 = 'Pd', 105, 4604
    Pd106 = 'Pd', 106, 4605
    Pd108 = 'Pd', 108, 4606
    Pd110 = 'Pd', 110, 4607
    Ag = 'Ag', None, 4701
    Ag107 = 'Ag', 107, 4702
    Ag109 = 'Ag', 109, 4703
    Cd = 'Cd', None, 4801
    Cd106 = 'Cd', 106, 4802
    Cd108 = 'Cd', 108, 4803
    Cd110 = 'Cd', 110, 4804
    Cd111 = 'Cd', 111, 4805
    Cd112 = 'Cd', 112, 4806
    Cd113 = 'Cd', 113, 4807
    Cd114 = 'Cd', 114, 4808
    Cd116 = 'Cd', 116, 4809
    In = 'In', None, 4901
    In113 = 'In', 113, 4902
    In115 = 'In', 115, 4903
    Sn = 'Sn', None, 5001
    Sn112 = 'Sn', 112, 5002
    Sn114 = 'Sn', 114, 5003
    Sn115 = 'Sn', 115, 5004
    Sn116 = 'Sn', 116, 5005
    Sn117 = 'Sn', 117, 5006
    Sn118 = 'Sn', 118, 5007
    Sn119 = 'Sn', 119, 5008
    Sn120 = 'Sn', 120, 5009
    Sn122 = 'Sn', 122, 5010
    Sn124 = 'Sn', 124, 5011
    Sb = 'Sb', None, 5101
    Sb121 = 'Sb', 121, 5102
    Sb123 = 'Sb', 123, 5103
    Te = 'Te', None, 5201
    Te120 = 'Te', 120, 5202
    Te122 = 'Te', 122, 5203
    Te123 = 'Te', 123, 5204
    Te124 = 'Te', 124, 5205
    Te125 = 'Te', 125, 5206
    Te126 = 'Te', 126, 5207
    Te128 = 'Te', 128, 5208
    Te130 = 'Te', 130, 5209
    I = 'I', None, 5301  # noqa: E741
    I127 = 'I', 127, 5302
    Xe = 'Xe', None, 5401
    Cs = 'Cs', None, 5501
    Cs133 = 'Cs', 133, 5502
    Ba = 'Ba', None, 5601
    Ba130 = 'Ba', 130, 5602
    Ba132 = 'Ba', 132, 5603
    Ba134 = 'Ba', 134, 5604
    Ba135 = 'Ba', 135, 5605
    Ba136 = 'Ba', 136, 5606
    Ba137 = 'Ba', 137, 5607
    Ba138 = 'Ba', 138, 5608
    La = 'La', None, 5701
    La138 = 'La', 138, 5702
    La139 = 'La', 139, 5703
    Ce = 'Ce', None, 5801
    Ce136 = 'Ce', 136, 5802
    Ce138 = 'Ce', 138, 5803
    Ce140 = 'Ce', 140, 5804
    Ce142 = 'Ce', 142, 5805
    Pr = 'Pr', None, 5901
    Pr141 = 'Pr', 141, 5902
    Nd = 'Nd', None, 6001
    Nd142 = 'Nd', 142, 6002
    Nd143 = 'Nd', 143, 6003
    Nd144 = 'Nd', 144, 6004
    Nd145 = 'Nd', 145, 6005
    Nd146 = 'Nd', 146, 6006
    Nd148 = 'Nd', 148, 6007
    Nd150 = 'Nd', 150, 6008
    Pm = 'Pm', None, 6101
    Sm = 'Sm', None, 6201
    Sm144 = 'Sm', 144, 6202
    Sm147 = 'Sm', 147, 6203
    Sm148 = 'Sm', 148, 6204
    Sm149 = 'Sm', 149, 6205
    Sm150 = 'Sm', 150, 6206
    Sm152 = 'Sm', 152, 6207
    Sm154 = 'Sm', 154, 6208
    Eu = 'Eu', None, 6301
    Eu151 = 'Eu', 151, 6302
    Eu153 = 'Eu', 153, 6303
    Gd = 'Gd', None, 6401
    Gd152 = 'Gd', 152, 6402
    Gd154 = 'Gd', 154, 6403
    Gd155 = 'Gd', 155, 6404
    Gd156 = 'Gd', 156, 6405
    Gd157 = 'Gd', 157, 6406
    Gd158 = 'Gd', 158, 6407
    Gd160 = 'Gd', 160, 6408
    Tb = 'Tb', None, 6501
    Tb159 = 'Tb', 159, 6502
    Dy = 'Dy', None, 6601
    Dy156 = 'Dy', 156, 6602
    Dy158 = 'Dy', 158, 6603
    Dy160 = 'Dy', 160, 6604
    Dy161 = 'Dy', 161, 6605
    Dy162 = 'Dy', 162, 6606
    Dy163 = 'Dy', 163, 6607
    Dy164 = 'Dy', 164, 6608
    Ho = 'Ho', None, 6701
    Ho165 = 'Ho', 165, 6702
    Er = 'Er', None, 6801
    Er162 = 'Er', 162, 6802
    Er164 = 'Er', 164, 6803
    Er166 = 'Er', 166, 6804
    Er167 = 'Er', 167, 6805
    Er168 = 'Er', 168, 6806
    Er170 = 'Er', 170, 6807
    Tm = 'Tm', None, 6901
    Tm169 = 'Tm', 169, 6902
    Yb = 'Yb', None, 7001
    Yb168 = 'Yb', 168, 7002
    Yb170 = 'Yb', 170, 7003
    Yb171 = 'Yb', 171, 7004
    Yb172 = 'Yb', 172, 7005
    Yb173 = 'Yb', 173, 7006
    Yb174 = 'Yb', 174, 7007
    Yb176 = 'Yb', 176, 7008
    Lu = 'Lu', None, 7101
    Lu175 = 'Lu', 175, 7102
    Lu176 = 'Lu', 176, 7103
    Hf = 'Hf', None, 7201
    Hf174 = 'Hf', 174, 7202
    Hf176 = 'Hf', 176, 7203
    Hf177 = 'Hf', 177, 7204
    Hf178 = 'Hf', 178, 7205
    Hf179 = 'Hf', 179, 7206
    Hf180 = 'Hf', 180, 7207
    Ta = 'Ta', None, 7301
    Ta180 = 'Ta', 180, 7302
    Ta181 = 'Ta', 181, 7303
    W = 'W', None, 7401
    W180 = 'W', 180, 7402
    W182 = 'W', 182, 7403
    W183 = 'W', 183, 7404
    W184 = 'W', 184, 7405
    W186 = 'W', 186, 7406
    Re = 'Re', None, 7501
    Re185 = 'Re', 185, 7502
    Re187 = 'Re', 187, 7503
    Os = 'Os', None, 7601
    Os184 = 'Os', 184, 7602
    Os186 = 'Os', 186, 7603
    Os187 = 'Os', 187, 7604
    Os188 = 'Os', 188, 7605
    Os189 = 'Os', 189, 7606
    Os190 = 'Os', 190, 7607
    Os192 = 'Os', 192, 7608
    Ir = 'Ir', None, 7701
    Pt = 'Pt', None, 7801
    Pt190 = 'Pt', 190, 7802
    Pt192 = 'Pt', 192, 7803
    Pt194 = 'Pt', 194, 7804
    Pt195 = 'Pt', 195, 7805
    Pt196 = 'Pt', 196, 7806
    Pt198 = 'Pt', 198, 7807
    Au = 'Au', None, 7901
    Au197 = 'Au', 197, 7902
    Hg = 'Hg', None, 8001
    Hg196 = 'Hg', 196, 8002
    Hg199 = 'Hg', 199, 8003
    Tl = 'Tl', None, 8101
    Tl203 = 'Tl', 203, 8102
    Tl205 = 'Tl', 205, 8103
    Pb = 'Pb', None, 8201
    Pb204 = 'Pb', 204, 8202
    Pb206 = 'Pb', 206, 8203
    Pb207 = 'Pb', 207, 8204
    Pb208 = 'Pb', 208, 8205
    Bi = 'Bi', None, 8301
    Bi209 = 'Bi', 209, 8302
    Ra = 'Ra', None, 8801
    Th = 'Th', None, 9001
    Th232 = 'Th', 232, 9002
    Pa = 'Pa', None, 9101
    U = 'U', None, 9201
    U233 = 'U', 233, 9202
    U234 = 'U', 234, 9203
    U235 = 'U', 235, 9204
    U238 = 'U', 238, 9205
