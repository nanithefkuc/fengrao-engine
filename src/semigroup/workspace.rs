//! Pre-allocated zero-steady-state-allocation workspaces for
//! [`super::Completer`] and [`super::Decoder`].

use alloc::vec::Vec;
use core::fmt;

use fgf::{Elem, FieldBuffer};

use crate::erasure::ErasureScratch;
use crate::error::Error;
use crate::evaluate::SolveLadder;
use crate::geometry::{bitset_words, charge_bytes, try_reserve_vec, try_vec_with_elem, vec_bytes};
use crate::identity::EngineToken;
use crate::locate::LocateScratch;
use crate::params::Limits;

use super::apery_hankel::AperyWorkspace;
use super::basis::LocatorStorage;
use super::general_csr::GeneralCsrWorkspace;
use super::validate::SemigroupPlan;

pub(crate) enum BackendWorkspace<F: FieldBuffer> {
    Apery(AperyWorkspace<F>),
    GeneralCsr(GeneralCsrWorkspace<F>),
}

impl<F: FieldBuffer> fmt::Debug for BackendWorkspace<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Apery(ws) => f.debug_tuple("Apery").field(ws).finish(),
            Self::GeneralCsr(ws) => f.debug_tuple("GeneralCsr").field(ws).finish(),
        }
    }
}

/// Opaque pre-allocated workspace for [`super::Completer`].
///
/// Allocated once via [`super::Completer::workspace`] and reused across
/// arbitrary syndrome completions with zero steady-state heap allocations.
pub struct CompleterWorkspace<F: FieldBuffer> {
    pub(crate) token: EngineToken,
    pub(crate) backend: BackendWorkspace<F>,
    pub(crate) completed_syndromes: Vec<Elem<F>>,
    pub(crate) footprint_indices: Vec<usize>,
    pub(crate) basis_storage: LocatorStorage<F>,
}

impl<F: FieldBuffer> fmt::Debug for CompleterWorkspace<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CompleterWorkspace")
            .field("backend", &self.backend)
            .field("completed_cap", &self.completed_syndromes.capacity())
            .field("footprint_cap", &self.footprint_indices.capacity())
            .field("basis_storage", &self.basis_storage)
            .finish_non_exhaustive()
    }
}

impl<F: FieldBuffer> CompleterWorkspace<F> {
    pub(crate) fn new_with_budget(
        token: EngineToken,
        alg_horizon: usize,
        multiplicity: usize,
        designed_distance: usize,
        plan: &SemigroupPlan<F>,
        budget: &mut usize,
        limits: Limits,
    ) -> Result<Self, Error> {
        let backend = match plan {
            SemigroupPlan::Apery(ap) => {
                BackendWorkspace::Apery(AperyWorkspace::new(ap, budget, limits)?)
            }
            SemigroupPlan::GeneralCsr(csr) => BackendWorkspace::GeneralCsr(
                GeneralCsrWorkspace::new(csr, alg_horizon, budget, limits)?,
            ),
        };

        let bms_stages = plan.bms_stage_count();
        let max_footprint = designed_distance.saturating_sub(1).min(bms_stages);
        let syn_bytes = vec_bytes::<Elem<F>>(alg_horizon, "completed syndromes")?;
        let fp_bytes = vec_bytes::<usize>(max_footprint, "footprint indices")?;

        charge_bytes(budget, syn_bytes, "completed syndromes", limits)?;
        charge_bytes(budget, fp_bytes, "footprint indices", limits)?;

        let basis_storage = LocatorStorage::new(multiplicity, bms_stages.max(1), budget, limits)?;

        Ok(Self {
            token,
            backend,
            completed_syndromes: try_reserve_vec(alg_horizon, "completed syndromes")?,
            footprint_indices: try_reserve_vec(max_footprint, "footprint indices")?,
            basis_storage,
        })
    }
}

/// Opaque pre-allocated workspace for [`super::Decoder`].
///
/// Allocated once via [`super::Decoder::workspace`] and reused across single-frame
/// and batch decoding calls with zero steady-state heap allocations.
pub struct Workspace<F: FieldBuffer> {
    pub(crate) token: EngineToken,
    pub(crate) completer: CompleterWorkspace<F>,
    pub(crate) erasure: ErasureScratch<F>,
    pub(crate) locate: LocateScratch<F>,
    pub(crate) solver: SolveLadder<F>,
    pub(crate) known_syndromes: Vec<Elem<F>>,
    pub(crate) sorted_erased: Vec<usize>,
    pub(crate) footprint_syndromes: Vec<Elem<F>>,
    pub(crate) solved_values: Vec<Elem<F>>,
    pub(crate) gen_order: Vec<usize>,
    pub(crate) seen_bits: Vec<u64>,
    pub(crate) out_positions: Vec<usize>,
    pub(crate) out_magnitudes: Vec<Elem<F>>,
}

impl<F: FieldBuffer> fmt::Debug for Workspace<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Workspace")
            .field("completer", &self.completer)
            .field("known_cap", &self.known_syndromes.capacity())
            .field("out_cap", &self.out_positions.capacity())
            .finish_non_exhaustive()
    }
}

impl<F: FieldBuffer> Workspace<F> {
    pub(crate) fn new(
        token: EngineToken,
        alg_horizon: usize,
        multiplicity: usize,
        designed_distance: usize,
        check_count: usize,
        point_count: usize,
        max_erasures: usize,
        plan: &SemigroupPlan<F>,
        limits: Limits,
    ) -> Result<Self, Error> {
        let mut budget = 0usize;
        let completer = CompleterWorkspace::new_with_budget(
            token.clone(),
            alg_horizon,
            multiplicity,
            designed_distance,
            plan,
            &mut budget,
            limits,
        )?;

        let max_terms = plan.bms_stage_count().max(1);
        let erasure = ErasureScratch::new(max_erasures, &mut budget, limits)?;
        let locate = LocateScratch::new(point_count, max_terms, &mut budget, limits)?;
        let solver = SolveLadder::new(max_erasures, &mut budget, limits)?;

        let known_bytes = vec_bytes::<Elem<F>>(check_count, "decoder known syndromes")?;
        let er_bytes = vec_bytes::<usize>(max_erasures, "decoder sorted erasures")?;
        let fp_syn_bytes = vec_bytes::<Elem<F>>(max_erasures, "decoder footprint syndromes")?;
        let solved_bytes = vec_bytes::<Elem<F>>(max_erasures, "decoder solved values")?;
        let order_bytes = vec_bytes::<usize>(multiplicity, "decoder generator order")?;
        let seen_len = bitset_words(point_count);
        let seen_bytes = vec_bytes::<u64>(seen_len, "decoder seen bitset")?;
        let out_pos_bytes = vec_bytes::<usize>(max_erasures, "decoder output positions")?;
        let out_mag_bytes = vec_bytes::<Elem<F>>(max_erasures, "decoder output magnitudes")?;

        charge_bytes(&mut budget, known_bytes, "decoder known syndromes", limits)?;
        charge_bytes(&mut budget, er_bytes, "decoder sorted erasures", limits)?;
        charge_bytes(
            &mut budget,
            fp_syn_bytes,
            "decoder footprint syndromes",
            limits,
        )?;
        charge_bytes(&mut budget, solved_bytes, "decoder solved values", limits)?;
        charge_bytes(&mut budget, order_bytes, "decoder generator order", limits)?;
        charge_bytes(&mut budget, seen_bytes, "decoder seen bitset", limits)?;
        charge_bytes(
            &mut budget,
            out_pos_bytes,
            "decoder output positions",
            limits,
        )?;
        charge_bytes(
            &mut budget,
            out_mag_bytes,
            "decoder output magnitudes",
            limits,
        )?;

        Ok(Self {
            token,
            completer,
            erasure,
            locate,
            solver,
            known_syndromes: try_reserve_vec(check_count, "decoder known syndromes")?,
            sorted_erased: try_reserve_vec(max_erasures, "decoder sorted erasures")?,
            footprint_syndromes: try_reserve_vec(max_erasures, "decoder footprint syndromes")?,
            solved_values: try_reserve_vec(max_erasures, "decoder solved values")?,
            gen_order: try_reserve_vec(multiplicity, "decoder generator order")?,
            seen_bits: try_vec_with_elem(0u64, seen_len, "decoder seen bitset")?,
            out_positions: try_reserve_vec(max_erasures, "decoder output positions")?,
            out_magnitudes: try_reserve_vec(max_erasures, "decoder output magnitudes")?,
        })
    }
}
