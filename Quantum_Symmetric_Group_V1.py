# Quantum_Symmetric_Group



#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Quantum Symmetric Group V1

OSNOVNA IDEJA
    Simetrična grupa S_39 deluje permutacijama oznaka brojeva.
    Hamiltonijan se gradi iz:
        P_ij - I;
        i * [P_0i, P_0j].

    P_ij je operator transpozicije.
    Komutator je [A, B] = A @ B - B @ A.

    Koeficijenti se uče iz istorijskih promena između susednih kola.
    Nema rangiranja pojedinačnih istorijskih učestalosti.

KVANTNI MODEL
    Qiskit računa U = exp(-i * vreme * H).
    Jednočestični prostor ima 39 aktivnih stanja.
    Kodira se na 6 kubita, sa 64 bazna stanja.
    Preostalih 25 stanja ne učestvuju u modelu.

    Sedam brojeva predstavlja antisimetrično sedmočestično stanje.
    Ekvivalentno predstavljanje ima sedam registara po 6 kubita.
    Ne formira se puni Statevector od 42 kubita.

    Za ovaj model postoji tačna redukcija:

        amplituda(S -> T) = det(U[T, S])
        P(T | S) = |det(U[T, S])|^2

    Qiskit operator neposredno određuje sve prediktivne amplitude.
    Determinanta nije dodatni klasični regresor.
    Ona je tačan račun amplitude antisimetričnog stanja.

NORMALIZACIJA
    U je unitaran na 39 aktivnih stanja.
    Po Cauchy–Binet identitetu:

        sum_{T: |T| = 7} |det(U[T, S])|^2 = 1.

    Nema pretpostavke normalne ili uniformne izlazne raspodele.
    Nema projekcije amplituda u 7 x 39.
    Nema matrice W, Ridge sloja ili klasifikatora.

UČENJE
    Iz svakog istorijskog prelaza izdvajaju se:
        brojevi koji izlaze iz kombinacije;
        brojevi koji ulaze u kombinaciju.

    Njihovi centrirani zajednički momenti određuju koeficijente
    generatora permutacija.

    Udeo orijentisanog dela i vreme evolucije biraju se validacijom.

HRONOLOGIJA
    Prvih 70% prelaza: trening.
    Sledećih 15%: izbor parametara.
    Poslednjih 15%: odvojeni test.

    Za test se operator ponovo uči na prvih 85% prelaza.
    Parametri izabrani validacijom ostaju zaključani.
    Završni operator uči se na svih N - 1 istorijskih prelaza.

OGRANIČENJA
    Model je prvog reda: neposredni ulaz je poslednja kombinacija.
    Operator sadrži informacije iz svih trening prelaza.
    Neinteragujući fermionski model ne opisuje proizvoljne
    višestruke zavisnosti.

    Ovo je lokalna kvantna simulacija sa efikasnom matematičkom
    redukcijom. Ne tvrdi se kvantno ubrzanje nad klasičnim računarom.

NEXT
    Pregled svih C(39, 7) kombinacija.
    Izbor najveće modelne verovatnoće uz najviše četiri
    uzastopna broja.

    Nema slučajnog generisanja.
    Nema dopunjavanja, zaokruživanja ili popravke duplikata.
    Nema uslova da kombinacija već postoji u istoriji.

OKRUŽENJE
    Python 3.11
    NumPy
    Qiskit 1.4.4
    M1, 16 GB RAM
"""

import hashlib
import math
import random
import re

from dataclasses import dataclass
from itertools import combinations, islice
from pathlib import Path

import numpy as np

from qiskit import QuantumCircuit
from qiskit.circuit.library import HamiltonianGate
from qiskit.quantum_info import Operator, Statevector


random.seed(39)
np.random.seed(39)



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4732_k97.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4732_k97_loto_2988.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4732_k97_loto_plus_1744.csv"),
)



DETAILS = False

NUMBER_COUNT = 39
PICK_COUNT = 7
MAX_CONSECUTIVE = 4

MIN_DRAWS = 100
TRAIN_FRACTION = 0.70
VALID_END_FRACTION = 0.85

# Biraju se isključivo na validaciji.
ORIENTATION_GRID = (0.0, 0.5, 1.0)
TIME_GRID = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)

# Mala memorijska potrošnja tokom potpune NEXT pretrage.
SEARCH_BATCH_SIZE = 8192

UNITARY_TOLERANCE = 1e-9
NORMALIZATION_TOLERANCE = 1e-7


def require(condition, message):
    if not bool(condition):
        raise ValueError(message)


def read_draws(path):
    """CSV bez zaglavlja: tačno sedam celih brojeva po redu."""
    rows = []

    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()

            if not text:
                continue

            fields = re.split(r"[,;\s]+", text)

            require(
                len(fields) == PICK_COUNT,
                f"{path.name}, red {line_number}: očekivano je 7 brojeva.",
            )
            require(
                all(re.fullmatch(r"[+-]?\d+", field) for field in fields),
                f"{path.name}, red {line_number}: neispravan ceo broj.",
            )

            values = tuple(int(field) for field in fields)

            require(
                all(1 <= value <= NUMBER_COUNT for value in values),
                f"{path.name}, red {line_number}: broj van opsega 1–39.",
            )
            require(
                len(set(values)) == PICK_COUNT,
                f"{path.name}, red {line_number}: ponovljen broj.",
            )

            # Sortiranje unutar kola ne menja hronologiju kola.
            rows.append(sorted(values))

    require(
        len(rows) >= MIN_DRAWS,
        f"{path.name}: potrebno je najmanje {MIN_DRAWS} kola.",
    )

    return np.asarray(rows, dtype=np.int64)


def binary_draws(draws):
    bits = np.zeros((len(draws), NUMBER_COUNT), dtype=np.float64)
    np.put_along_axis(bits, draws - 1, 1.0, axis=1)

    require(
        np.all(bits.sum(axis=1) == PICK_COUNT),
        "Binarno kodiranje nije ispravno.",
    )

    return bits


def double_center(values):
    """
    Uklanja sredine po kolonama i po redovima.
    Ovo nije pretpostavka normalne raspodele.
    """
    centered = values - values.mean(axis=0, keepdims=True)
    centered -= centered.mean(axis=1, keepdims=True)
    return centered


def fit_exchange_moments(bits, transition_count):
    """
    Koristi tačno prvih transition_count istorijskih prelaza.

    Prelaz t:
        bits[t] -> bits[t + 1]
    """
    require(
        1 <= transition_count < len(bits),
        "Neispravan broj trening prelaza.",
    )

    previous = bits[:transition_count]
    following = bits[1:transition_count + 1]

    leaving = previous * (1.0 - following)
    entering = (1.0 - previous) * following

    require(
        np.all(leaving.sum(axis=1) == entering.sum(axis=1)),
        "Broj izlazaka i ulazaka u kombinaciju nije jednak.",
    )

    leaving = double_center(leaving)
    entering = double_center(entering)

    covariance = leaving.T @ entering / transition_count

    require(
        np.isfinite(covariance).all(),
        "Naučeni zajednički momenti nisu konačni.",
    )
    require(
        np.allclose(covariance.sum(axis=0), 0.0, atol=1e-10)
        and np.allclose(covariance.sum(axis=1), 0.0, atol=1e-10),
        "Centriranje koeficijenata razmene nije ispravno.",
    )

    return covariance


def build_hamiltonian(covariance, orientation):
    """
    Eksplicitna konstrukcija iz generatora simetrične grupe.

    Realni deo:
        sum_{i<j} S_ij * (P_ij - I)

    Imaginarni deo:
        i * orientation *
        sum_{1<=i<j} A_ij * [P_0i, P_0j]

    S = (C + C.T) / 2
    A = (C - C.T) / 2

    Zbog nultih suma redova, konstrukcija obnavlja S + i*orientation*A.

    Oznaka 0 služi samo kao oslonac pri izboru generatora.
    Ne daje prvom Loto broju poseban prediktivni status.
    """
    n = covariance.shape[0]

    require(
        covariance.shape == (n, n) and n >= 2,
        "Neispravan oblik matrice zajedničkih momenata.",
    )

    symmetric = 0.5 * (covariance + covariance.T)
    antisymmetric = 0.5 * (covariance - covariance.T)

    hamiltonian = np.zeros((n, n), dtype=np.complex128)

    # P_ij - I ima dve pozitivne vandijagonalne jedinice
    # i dve negativne dijagonalne jedinice.
    for i in range(n):
        for j in range(i + 1, n):
            coefficient = symmetric[i, j]

            hamiltonian[i, j] += coefficient
            hamiltonian[j, i] += coefficient
            hamiltonian[i, i] -= coefficient
            hamiltonian[j, j] -= coefficient

    # Komutatori transpozicija daju orijentisane trocikluse.
    for i in range(1, n):
        for j in range(i + 1, n):
            coefficient = 1j * orientation * antisymmetric[i, j]

            hamiltonian[i, j] += coefficient
            hamiltonian[j, i] -= coefficient

            hamiltonian[0, i] += coefficient
            hamiltonian[i, 0] -= coefficient

            hamiltonian[0, j] -= coefficient
            hamiltonian[j, 0] += coefficient

    reference = symmetric + 1j * orientation * antisymmetric

    require(
        np.allclose(hamiltonian, reference, atol=1e-10),
        "Generatori permutacija ne obnavljaju naučeni Hamiltonijan.",
    )
    require(
        np.allclose(hamiltonian, hamiltonian.conj().T, atol=1e-10),
        "Hamiltonijan nije hermitski.",
    )

    eigenvalues = np.linalg.eigvalsh(hamiltonian)
    scale = float(np.max(np.abs(eigenvalues)))

    require(
        scale > 1e-12,
        "Istorija ne daje netrivijalan operator razmene.",
    )

    # Jedinstvena skala omogućava poređenje vremena evolucije.
    hamiltonian /= scale

    require(
        np.allclose(hamiltonian.sum(axis=1), 0.0, atol=1e-9),
        "Hamiltonijan ne čuva konstantni smer reprezentacije.",
    )

    return hamiltonian


@dataclass
class Evolution:
    unitary: np.ndarray
    circuit: QuantumCircuit
    full_unitary: np.ndarray


def quantum_evolution(hamiltonian, evolution_time):
    """
    Glavni kvantni deo predikcije.

    Qiskit računa operator kola.
    Nema rezervnog klasičnog prediktora.
    """
    n = len(hamiltonian)
    n_qubits = (n - 1).bit_length()
    dimension = 2 ** n_qubits

    padded = np.zeros((dimension, dimension), dtype=np.complex128)
    padded[:n, :n] = hamiltonian

    circuit = QuantumCircuit(n_qubits)
    circuit.append(
        HamiltonianGate(padded, float(evolution_time)),
        range(n_qubits),
    )

    full_unitary = np.asarray(
        Operator(circuit).data,
        dtype=np.complex128,
    )

    require(
        np.isfinite(full_unitary).all(),
        "Qiskit operator sadrži neispravne vrednosti.",
    )
    require(
        np.allclose(
            full_unitary.conj().T @ full_unitary,
            np.eye(dimension),
            atol=UNITARY_TOLERANCE,
            rtol=0.0,
        ),
        "Qiskit evolucija nije unitarna.",
    )

    if dimension > n:
        require(
            np.allclose(full_unitary[n:, :n], 0.0, atol=1e-12),
            "Amplituda je prešla u neaktivna bazna stanja.",
        )

    # Uklanjaju se samo neaktivna stanja kodiranja.
    # Ovo nije projekcija amplituda u matricu 7 x 39.
    unitary = full_unitary[:n, :n].copy()

    require(
        np.allclose(
            unitary @ np.ones(n),
            np.ones(n),
            atol=UNITARY_TOLERANCE,
            rtol=0.0,
        ),
        "Operator ne čuva konstantni smer reprezentacije.",
    )

    return Evolution(
        unitary=unitary,
        circuit=circuit,
        full_unitary=full_unitary,
    )


def joint_log_probabilities(unitary, previous, following):
    """
    Ulazi su kombinacije sa indeksima 0..38.

    Formiraju se samo male matrice 7 x 7 za konkretne prelaze.
    Ne formira se regresioni izlaz 7 x 39.
    """
    previous = np.atleast_2d(previous).astype(np.intp, copy=False)
    following = np.atleast_2d(following).astype(np.intp, copy=False)

    require(
        previous.shape[1] == following.shape[1],
        "Ulazna i izlazna kombinacija imaju različite veličine.",
    )
    require(
        len(previous) == len(following) or len(previous) == 1,
        "Neusklađen broj ulaznih i izlaznih kombinacija.",
    )

    blocks = unitary[
        following[:, :, None],
        previous[:, None, :],
    ]

    _, log_absolute_determinant = np.linalg.slogdet(blocks)
    log_probability = 2.0 * log_absolute_determinant

    require(
        not np.isnan(log_probability).any(),
        "Determinantalna verovatnoća nije definisana.",
    )
    require(
        np.max(log_probability) <= 1e-8,
        "Verovatnoća kombinacije prelazi jedan.",
    )

    # Uklanja samo pozitivan numerički ostatak oko log(1).
    # Nulte verovatnoće ostaju nulte; ne dodaje se veštački minimum.
    return np.minimum(log_probability, 0.0)


@dataclass
class Metrics:
    count: int
    nll: float
    zero_probability_count: int


def evaluate(unitary, previous, following):
    log_probability = joint_log_probabilities(
        unitary,
        previous,
        following,
    )

    return Metrics(
        count=len(log_probability),
        nll=float(np.mean(-log_probability)),
        zero_probability_count=int(
            np.count_nonzero(np.isneginf(log_probability))
        ),
    )


def print_metrics(label, metrics):
    print(
        f"{label}: NLL {metrics.nll:.6f}"
        f" | kola {metrics.count}"
        f" | nulta masa {metrics.zero_probability_count}"
    )


def allowed_combinations(rows, max_run):
    """Jedino ograničenje obrasca: najviše max_run uzastopnih."""
    allowed = np.ones(len(rows), dtype=bool)
    pick_count = rows.shape[1]

    if max_run >= pick_count:
        return allowed

    differences = np.diff(rows, axis=1)

    for start in range(pick_count - max_run):
        forbidden = np.all(
            differences[:, start:start + max_run] == 1,
            axis=1,
        )
        allowed &= ~forbidden

    return allowed


@dataclass
class SearchResult:
    combination: np.ndarray
    log_probability: float
    total_probability: float
    checked: int
    unrestricted_log_probability: float


def exhaustive_map(
    unitary,
    previous,
    max_run=MAX_CONSECUTIVE,
    batch_size=SEARCH_BATCH_SIZE,
):
    """
    Potpuna deterministička pretraga.

    Sve kombinacije učestvuju u proveri normalizacije.
    Ograničenje uzastopnih brojeva primenjuje se samo na NEXT izbor.

    Maksimum je potpun u granicama numerike dvostruke preciznosti.
    """
    previous = np.asarray(previous, dtype=np.intp)
    n = len(unitary)
    pick_count = len(previous)

    require(
        len(np.unique(previous)) == pick_count,
        "Početna kombinacija sadrži duplikate.",
    )
    require(
        1 <= pick_count <= n and max_run >= 1 and batch_size >= 1,
        "Neispravni parametri potpune pretrage.",
    )

    expected_count = math.comb(n, pick_count)
    iterator = combinations(range(n), pick_count)

    best_combination = None
    best_log_probability = -np.inf
    unrestricted_best = -np.inf

    probability_sums = []
    checked = 0

    while True:
        block = list(islice(iterator, batch_size))

        if not block:
            break

        rows = np.asarray(block, dtype=np.intp)
        log_probability = joint_log_probabilities(
            unitary,
            previous,
            rows,
        )

        probability_sums.append(
            float(np.sum(np.exp(log_probability), dtype=np.float64))
        )

        unrestricted_best = max(
            unrestricted_best,
            float(np.max(log_probability)),
        )

        allowed = allowed_combinations(rows, max_run)
        scores = np.where(allowed, log_probability, -np.inf)

        selected = int(np.argmax(scores))
        selected_score = float(scores[selected])

        # Kombinacije stižu leksikografskim redom.
        # Pri potpuno jednakim masama ostaje prvi maksimum.
        if selected_score > best_log_probability:
            best_log_probability = selected_score
            best_combination = rows[selected].copy()

        checked += len(rows)

    require(
        checked == expected_count,
        "Nisu pregledane sve kombinacije.",
    )
    require(
        best_combination is not None,
        "Model nema dozvoljenu kombinaciju sa pozitivnom masom.",
    )

    total_probability = math.fsum(probability_sums)

    require(
        abs(total_probability - 1.0) <= NORMALIZATION_TOLERANCE,
        f"Raspodela nije normalizovana: suma={total_probability:.12f}.",
    )
    require(
        allowed_combinations(best_combination[None, :], max_run)[0],
        "NEXT krši ograničenje uzastopnih brojeva.",
    )

    verified_log_probability = float(
        joint_log_probabilities(
            unitary,
            previous,
            best_combination,
        )[0]
    )

    require(
        np.isclose(
            verified_log_probability,
            best_log_probability,
            atol=1e-10,
            rtol=0.0,
        ),
        "Masa izabranog maksimuma nije dosledna.",
    )

    return SearchResult(
        combination=best_combination,
        log_probability=best_log_probability,
        total_probability=total_probability,
        checked=checked,
        unrestricted_log_probability=unrestricted_best,
    )


def correlation_projector(unitary, previous):
    """
    Tačan jednočestični korelacioni operator završnog stanja.
    Koristi se za proveru, ne za zamenu determinantalnog dekodera.
    """
    occupation = np.zeros(len(unitary), dtype=np.float64)
    occupation[np.asarray(previous, dtype=np.intp)] = 1.0

    projector = (
        unitary
        @ np.diag(occupation)
        @ unitary.conj().T
    )

    require(
        np.allclose(projector, projector.conj().T, atol=1e-9),
        "Korelacioni operator nije hermitski.",
    )
    require(
        np.allclose(projector @ projector, projector, atol=1e-9),
        "Korelacioni operator nije projektor.",
    )
    require(
        np.isclose(
            np.trace(projector).real,
            len(previous),
            atol=1e-9,
        ),
        "Kvantna evolucija ne čuva broj izabranih elemenata.",
    )

    return projector


def internal_checks():
    """
    Male determinističke provere.
    Izvršavaju se tek kada korisnik pokrene ovaj fajl.
    """
    raw = np.array(
        [
            [0.0, 1.0, -0.3, 0.4],
            [-0.2, 0.1, 0.9, -0.5],
            [0.6, -0.8, 0.2, 1.1],
            [0.4, 0.7, -0.6, -0.1],
        ],
        dtype=np.float64,
    )

    centering = np.eye(4) - np.ones((4, 4)) / 4.0
    covariance = centering @ raw @ centering

    hamiltonian = build_hamiltonian(covariance, orientation=0.6)

    # Promena oznaka mora dati odgovarajuće permutovan operator.
    permutation = np.array([2, 0, 3, 1])
    permuted_covariance = covariance[np.ix_(permutation, permutation)]

    permuted_hamiltonian = build_hamiltonian(
        permuted_covariance,
        orientation=0.6,
    )

    require(
        np.allclose(
            permuted_hamiltonian,
            hamiltonian[np.ix_(permutation, permutation)],
            atol=1e-10,
        ),
        "Konstrukcija nije ekvivarijantna na permutacije oznaka.",
    )

    evolution = quantum_evolution(hamiltonian, evolution_time=1.3)
    unitary = evolution.unitary
    previous = np.array([0, 2], dtype=np.intp)

    # Direktna simulacija dva antisimetrična registra,
    # svaki sa po dva kubita.
    initial = np.zeros(16, dtype=np.complex128)
    initial[previous[0] + 4 * previous[1]] = 1.0 / np.sqrt(2.0)
    initial[previous[1] + 4 * previous[0]] = -1.0 / np.sqrt(2.0)

    direct = Statevector(initial)
    direct = direct.evolve(evolution.circuit, qargs=[0, 1])
    direct = direct.evolve(evolution.circuit, qargs=[2, 3])

    candidates = np.asarray(list(combinations(range(4), 2)), dtype=np.intp)
    predicted_probability = np.exp(
        joint_log_probabilities(unitary, previous, candidates)
    )

    direct_probability = []

    for first, second in candidates:
        value = (
            abs(direct.data[first + 4 * second]) ** 2
            + abs(direct.data[second + 4 * first]) ** 2
        )
        direct_probability.append(value)

    require(
        np.allclose(
            predicted_probability,
            direct_probability,
            atol=1e-10,
        ),
        "Determinante se razlikuju od direktne kvantne simulacije.",
    )
    require(
        np.isclose(predicted_probability.sum(), 1.0, atol=1e-10),
        "Mala zajednička raspodela nije normalizovana.",
    )

    duplicate_mass = sum(
        abs(direct.data[index + 4 * index]) ** 2
        for index in range(4)
    )
    require(
        duplicate_mass < 1e-12,
        "Antisimetrično stanje dozvoljava dupliranje istog broja.",
    )

    # Redosled istih brojeva sme promeniti znak amplitude,
    # ali ne sme promeniti verovatnoću kombinacije.
    reversed_probability = np.exp(
        joint_log_probabilities(
            unitary,
            previous[::-1],
            candidates[:, ::-1],
        )
    )
    require(
        np.allclose(
            predicted_probability,
            reversed_probability,
            atol=1e-12,
        ),
        "Verovatnoća zavisi od redosleda iste kombinacije.",
    )

    search = exhaustive_map(
        unitary,
        previous,
        max_run=1,
        batch_size=3,
    )

    allowed = allowed_combinations(candidates, max_run=1)
    brute_maximum = float(np.max(predicted_probability[allowed]))

    require(
        np.isclose(
            np.exp(search.log_probability),
            brute_maximum,
            atol=1e-12,
        ),
        "Potpuni dekoder nije izabrao dozvoljeni maksimum.",
    )

    # Identitet mora dati masu jedan početnoj kombinaciji.
    identity = np.eye(4, dtype=np.complex128)
    same_log_probability = joint_log_probabilities(
        identity,
        previous,
        previous,
    )[0]
    other_log_probability = joint_log_probabilities(
        identity,
        previous,
        np.array([0, 1]),
    )[0]

    require(
        np.isclose(same_log_probability, 0.0, atol=1e-12),
        "Identitet ne čuva početnu kombinaciju.",
    )
    require(
        np.isneginf(other_log_probability),
        "Nulta masa je nepravilno zamenjena pozitivnom masom.",
    )

    correlation_projector(unitary, previous)


def run_file(path):
    draws = read_draws(path)
    indices = draws - 1
    bits = binary_draws(draws)

    transition_count = len(draws) - 1
    train_end = int(TRAIN_FRACTION * transition_count)
    valid_end = int(VALID_END_FRACTION * transition_count)

    require(
        0 < train_end < valid_end < transition_count,
        "Neispravna hronološka podela.",
    )

    print()
    print(path.name)

    train_covariance = fit_exchange_moments(bits, train_end)

    valid_previous = indices[train_end:valid_end]
    valid_following = indices[train_end + 1:valid_end + 1]

    best_nll = np.inf
    best_orientation = None
    best_time = None
    best_validation = None

    for orientation in ORIENTATION_GRID:
        hamiltonian = build_hamiltonian(
            train_covariance,
            orientation,
        )

        for evolution_time in TIME_GRID:
            evolution = quantum_evolution(
                hamiltonian,
                evolution_time,
            )

            metrics = evaluate(
                evolution.unitary,
                valid_previous,
                valid_following,
            )

            if (
                np.isfinite(metrics.nll)
                and metrics.nll < best_nll - 1e-12
            ):
                best_nll = metrics.nll
                best_orientation = float(orientation)
                best_time = float(evolution_time)
                best_validation = metrics

    require(
        best_validation is not None,
        "Nijedan kandidat nema konačnu validacionu grešku.",
    )

    # Parametri su zaključani pre pristupa test rezultatima.
    test_covariance = fit_exchange_moments(bits, valid_end)
    test_hamiltonian = build_hamiltonian(
        test_covariance,
        best_orientation,
    )
    test_evolution = quantum_evolution(
        test_hamiltonian,
        best_time,
    )

    test_metrics = evaluate(
        test_evolution.unitary,
        indices[valid_end:transition_count],
        indices[valid_end + 1:],
    )

    print_metrics("Validacija", best_validation)
    print_metrics("Test", test_metrics)

    # Završni operator koristi svih N - 1 istorijskih prelaza.
    final_covariance = fit_exchange_moments(
        bits,
        transition_count,
    )
    final_hamiltonian = build_hamiltonian(
        final_covariance,
        best_orientation,
    )
    final_evolution = quantum_evolution(
        final_hamiltonian,
        best_time,
    )

    previous = indices[-1]
    projector = correlation_projector(
        final_evolution.unitary,
        previous,
    )

    total_combinations = math.comb(NUMBER_COUNT, PICK_COUNT)
    formatted_count = f"{total_combinations:,}".replace(",", ".")
    print(f"Računam NEXT: pregled {formatted_count} kombinacija.")

    result = exhaustive_map(
        final_evolution.unitary,
        previous,
    )
    next_numbers = result.combination + 1

    require(
        len(next_numbers) == PICK_COUNT
        and len(np.unique(next_numbers)) == PICK_COUNT,
        "NEXT nema sedam različitih brojeva.",
    )
    require(
        np.all((next_numbers >= 1) & (next_numbers <= NUMBER_COUNT)),
        "NEXT sadrži broj van opsega 1–39.",
    )

    print(
        "NEXT:",
        " ".join(f"{int(value):02d}" for value in next_numbers),
    )

    if DETAILS:
        print(
            f"Kola: {len(draws)}"
            f" | Završnih prelaza: {transition_count}"
        )
        print(
            f"Trening: {train_end}"
            f" | Validacija: {valid_end - train_end}"
            f" | Test: {transition_count - valid_end}"
        )
        print(
            f"Orijentisani deo: {best_orientation:g}"
            f" | Vreme evolucije: {best_time:g}"
        )
        print(
            f"Suma mase svih kombinacija: "
            f"{result.total_probability:.12f}"
        )
        print(
            f"Masa NEXT unutar modela: "
            f"{np.exp(result.log_probability):.12g}"
        )

        if (
            result.unrestricted_log_probability
            > result.log_probability + 1e-10
        ):
            print(
                "Neograničeni maksimum krši ograničenje uzastopnih brojeva."
            )
            print(
                "NEXT je maksimum uz najviše četiri uzastopna broja."
            )

    return {
        "file": path.name,
        "next": tuple(int(value) for value in next_numbers),
        "history_hash": hashlib.sha256(draws.tobytes()).hexdigest(),
        "projector": projector,
    }


def check_cross_file_results(results):
    groups = {}

    for result in results:
        groups.setdefault(result["next"], []).append(result)

    for group in groups.values():
        if len(group) < 2:
            continue

        print()
        print(
            "Provera istog NEXT:",
            " | ".join(item["file"] for item in group),
        )

        if len({item["history_hash"] for item in group}) == 1:
            print("Učitane istorije su identične.")
        else:
            print("Istorije se razlikuju; operatori su učeni zasebno.")

        reference = group[0]["projector"]
        same_state = all(
            np.allclose(
                reference,
                item["projector"],
                atol=1e-10,
                rtol=0.0,
            )
            for item in group[1:]
        )

        if same_state:
            print(
                "Završni korelacioni operatori su jednaki;"
                " rezultat zahteva detaljniju proveru."
            )
        else:
            print(
                "Završni korelacioni operatori se razlikuju;"
                " isti maksimum ostaje nepromenjen."
            )


def main():
    print("Quantum Symmetric Group V1")
    print("S_39 | kvantne razmene | antisimetrične amplitude")
    print("Validacija i test: NLL cele kombinacije; niže je bolje.")

    internal_checks()

    if DETAILS:
        print("Ugrađene matematičke i kvantne provere: prošle.")

    results = []
    failures = []

    for path in FILES:
        try:
            results.append(run_file(path))
        except Exception as error:
            failures.append(path.name)
            print()
            print(f"GREŠKA — {path.name}")
            print(f"{type(error).__name__}: {error}")

    check_cross_file_results(results)

    if failures:
        print()
        print("Nisu završeni svi CSV fajlovi.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()



"""
Quantum Symmetric Group V1
S_39 | kvantne razmene | antisimetrične amplitude
Validacija i test: NLL cele kombinacije; niže je bolje.

loto7_4732_k97.csv
Validacija: NLL 17.786748 | kola 710 | nulta masa 0
Test: NLL 17.903359 | kola 710 | nulta masa 0
Računam NEXT: pregled 15.380.937 kombinacija.
NEXT: 16 18 23 25 31 37 39

loto7_4732_k97_loto_2988.csv
Validacija: NLL 17.754998 | kola 448 | nulta masa 0
Test: NLL 17.745768 | kola 449 | nulta masa 0
Računam NEXT: pregled 15.380.937 kombinacija.
NEXT: 01 04 22 24 35 36 38

loto7_4732_k97_loto_plus_1744.csv
Validacija: NLL 17.680623 | kola 261 | nulta masa 0
Test: NLL 17.640766 | kola 262 | nulta masa 0
Računam NEXT: pregled 15.380.937 kombinacija.
NEXT: 01 02 04 12 13 22 34
"""



"""
Symmetric Group

Simetrična grupa ima neposrednu vezu sa strukturom kombinacija i stvarnu primenu u kvantnom računanju.

- Permutacije sedam pozicija: promena redosleda istih brojeva ne menja kombinaciju.
- Permutacije 39 oznaka brojeva: deluju na prostor svih sedmočlanih kombinacija.

Kvantna šetnja po Džonsonovom grafu \(J(39,7)\). Svaki čvor predstavlja celu kombinaciju. Prelaz menja jedan izabrani broj jednim neizabranim, pa automatski čuva sedam različitih brojeva. Ovakvi grafovi koriste se u kvantnim šetnjama. 

Iz istorijskih prelaza učim parametre evolucije amplituda. 

Koristim antisimetričnu reprezentaciju permutacija: kvantna razmena čuva sedam različitih brojeva, a amplitude određuju verovatnoću cele kombinacije.

Razmene nose znake antisimetrične reprezentacije. 
Takav model dopušta tačan račun preko malog Qiskit operatora, bez simulacije svih 42 kubita. 
Za završni NEXT pregledaju se sve kombinacije; validacija i test mere verovatnoću stvarno izvučenih kombinacija.


Definisao sam vezu sa simetričnom grupom: Hamiltonijan se gradi iz naučenih koeficijenata razmena i komutatora razmena. 
Qiskit računa njegovu evoluciju, a determinanta daje amplitudu cele sedmočlane kombinacije.

Redukcija čuva sve kombinacije 7/39. 
Najskuplji korak je završni pregled svih 15.380.937 kombinacija po CSV-u, u malim blokovima. 
U V1 ostaje ograničenje prvog reda: poslednje kolo je neposredan ulaz, dok se operator uči iz cele dostupne trening istorije.


V1 koristi Qiskit evoluciju generatora permutacija. 
Verovatnoća cele kombinacije računa se iz kvantnih amplituda, preko determinante. 
Ova redukcija je tačna za izabrani model neinteragujućih fermiona i omogućava lokalnu simulaciju. 

Ograničenje: neposredni ulaz je poslednje kolo; operator se uči iz svih trening prelaza. 
Validacija i test prikazuju NLL cele kombinacije — niže je bolje. 
Završni NEXT traži se među svim kombinacijama, u malim blokovima.
"""
