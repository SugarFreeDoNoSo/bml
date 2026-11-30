//! Micro-fragmentación AOT y formato binario `.bmlgraph`.
//!
//! El compilador empaqueta el DAG linealizado en fragmentos cuyo tamaño
//! de memoria pre-asignado no supera el umbral de caché objetivo (32 KB
//! para L1 por defecto, configurable a L3).
//!
//! # Formato `.bmlgraph`
//!
//! ```text
//! [magic: u32 = 0x4C4D4247]  // "BMLG" en little-endian
//! [version: u32]
//! [num_fragments: u32]
//! [fragment_0_size: u32]
//! [fragment_0_ops: ...]
//! [fragment_1_size: u32]
//! [fragment_1_ops: ...]
//! ...
//! [constant_count: u64]    // v2 and later
//! [constants: f64 LE ...] // v2 and later
//! ```
//!
//! Cada fragmento es un subconjunto contiguo de operaciones RPN. El
//! runtime ejecuta los fragmentos en orden, manteniendo el estado de
//! la pila entre fragmentos.

use crate::rpn::{RpnOp, RpnProgram};

/// Magic number de `.bmlgraph`: `0x4C4D4247` ("BMLG" en little-endian).
pub const BMLGRAPH_MAGIC: u32 = 0x4C4D4247;

/// Versión del formato `.bmlgraph`.
pub const BMLGRAPH_VERSION: u32 = 2;

/// Single-file format supporting explicit indexed input/constant loads.
/// Graphs using only historical opcodes retain their original v2 bytes.
pub const BMLGRAPH_CONTEXT_VERSION: u32 = 3;
/// Format supporting finite maximum selection. Older opcode bytes are unchanged.
pub const BMLGRAPH_SELECTION_VERSION: u32 = 4;

/// Umbral por defecto: 32 KB (L1 cache).
pub const DEFAULT_L1_THRESHOLD: usize = 32 * 1024;

/// Umbral para L3 cache: 1 MB.
pub const L3_THRESHOLD: usize = 1024 * 1024;

/// Un fragmento del grafo BML.
///
/// Contiene un subconjunto contiguo de operaciones RPN. El tamaño
/// del fragmento (en bytes) no supera el umbral de caché objetivo.
#[derive(Debug, Clone, PartialEq)]
pub struct Fragment {
    /// Operaciones RPN del fragmento.
    pub ops: Vec<RpnOp>,
}

impl Fragment {
    /// Crea un fragmento vacío.
    pub fn new() -> Self {
        Self { ops: Vec::new() }
    }

    /// Número de operaciones.
    pub fn len(&self) -> usize {
        self.ops.len()
    }

    /// Returns `true` si el fragmento no tiene operaciones.
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// Tamaño del fragmento en bytes.
    pub fn byte_size(&self) -> usize {
        self.ops.len() * std::mem::size_of::<RpnOp>()
    }

    /// Agrega una operación al fragmento.
    pub fn push(&mut self, op: RpnOp) {
        self.ops.push(op);
    }

    /// Evalúa el fragmento sobre una pila dada.
    ///
    /// A diferencia de [`RpnProgram::evaluate`], esta función recibe
    /// una pila preexistente (que puede tener valores de fragmentos
    /// anteriores) y la modifica in-place.
    pub fn evaluate_on_stack(&self, stack: &mut Vec<f64>) {
        let ctx = bml_domain::EvalContext::new(&[], &[]);
        self.evaluate_on_stack_with_ctx(stack, &ctx);
    }

    /// Evalúa el fragmento sobre una pila con contexto de inputs y pesos.
    pub fn evaluate_on_stack_with_ctx(&self, stack: &mut Vec<f64>, ctx: &bml_domain::EvalContext) {
        if crate::rpn::uses_counter_loops(&self.ops) {
            if crate::rpn::evaluate_indexed_ops(&self.ops, stack, ctx, 0).is_err() {
                stack.clear();
                stack.push(f64::NAN);
            }
            return;
        }
        let mut i = 0;
        while i < self.ops.len() {
            match self.ops[i] {
                RpnOp::One => stack.push(1.0),
                RpnOp::Zero => stack.push(0.0),
                RpnOp::Var(id) => stack.push(ctx.get_var(id)),
                RpnOp::Const(id) => stack.push(ctx.get_const(id)),
                RpnOp::ContextVarIndexed { base } => {
                    let offset = stack.pop().unwrap_or(f64::NAN);
                    stack.push(
                        crate::rpn::context_index(base, offset)
                            .map_or(f64::NAN, |id| ctx.get_var(id)),
                    );
                }
                RpnOp::ContextConstIndexed { base } => {
                    let offset = stack.pop().unwrap_or(f64::NAN);
                    stack.push(
                        crate::rpn::context_index(base, offset)
                            .map_or(f64::NAN, |id| ctx.get_const(id)),
                    );
                }
                RpnOp::VarIndexed { base: _ } => {
                    let _offset = stack.pop().unwrap_or(0.0);
                    stack.push(f64::NAN);
                }
                RpnOp::StoreResult { slot: _ } => {
                    let _offset = stack.pop().unwrap_or(0.0);
                    let _value = stack.pop().unwrap_or(0.0);
                }
                RpnOp::Bml => {
                    let b = stack.pop().unwrap();
                    let a = stack.pop().unwrap();
                    stack.push(bml_domain::bml_base_op(a, b));
                }
                RpnOp::Dup => {
                    let v = *stack.last().unwrap();
                    stack.push(v);
                }
                RpnOp::FAdd => {
                    let b = stack.pop().unwrap_or(0.0);
                    let a = stack.pop().unwrap_or(0.0);
                    stack.push(a + b);
                }
                RpnOp::FMul => {
                    let b = stack.pop().unwrap_or(0.0);
                    let a = stack.pop().unwrap_or(0.0);
                    stack.push(a * b);
                }
                RpnOp::FMax => {
                    let right = stack.pop().unwrap_or(f64::NAN);
                    let left = stack.pop().unwrap_or(f64::NAN);
                    stack.push(crate::rpn::finite_max(left, right));
                }
                RpnOp::Pick { depth } => {
                    let d = depth as usize;
                    let idx = stack.len().saturating_sub(1 + d);
                    let v = stack.get(idx).copied().unwrap_or(0.0);
                    stack.push(v);
                }
                RpnOp::Drop => {
                    stack.pop();
                }
                RpnOp::Swap => {
                    let len = stack.len();
                    if len >= 2 {
                        stack.swap(len - 1, len - 2);
                    }
                }
                RpnOp::Loop { count, body_len } => {
                    let body_start = i + 1;
                    let body_end = body_start + body_len as usize;
                    for _ in 0..count {
                        let mut j = body_start;
                        while j < body_end {
                            match self.ops[j] {
                                RpnOp::One => stack.push(1.0),
                                RpnOp::Zero => stack.push(0.0),
                                RpnOp::Var(id) => stack.push(ctx.get_var(id)),
                                RpnOp::Const(id) => stack.push(ctx.get_const(id)),
                                RpnOp::ContextVarIndexed { base } => {
                                    let offset = stack.pop().unwrap_or(f64::NAN);
                                    stack.push(
                                        crate::rpn::context_index(base, offset)
                                            .map_or(f64::NAN, |id| ctx.get_var(id)),
                                    );
                                }
                                RpnOp::ContextConstIndexed { base } => {
                                    let offset = stack.pop().unwrap_or(f64::NAN);
                                    stack.push(
                                        crate::rpn::context_index(base, offset)
                                            .map_or(f64::NAN, |id| ctx.get_const(id)),
                                    );
                                }
                                RpnOp::VarIndexed { base: _ } => {
                                    let _offset = stack.pop().unwrap_or(0.0);
                                    stack.push(f64::NAN);
                                }
                                RpnOp::StoreResult { slot: _ } => {
                                    let _offset = stack.pop().unwrap_or(0.0);
                                    let _value = stack.pop().unwrap_or(0.0);
                                }
                                RpnOp::Bml => {
                                    let b = stack.pop().unwrap();
                                    let a = stack.pop().unwrap();
                                    stack.push(bml_domain::bml_base_op(a, b));
                                }
                                RpnOp::Dup => {
                                    let v = *stack.last().unwrap();
                                    stack.push(v);
                                }
                                RpnOp::FAdd => {
                                    let b = stack.pop().unwrap_or(0.0);
                                    let a = stack.pop().unwrap_or(0.0);
                                    stack.push(a + b);
                                }
                                RpnOp::FMul => {
                                    let b = stack.pop().unwrap_or(0.0);
                                    let a = stack.pop().unwrap_or(0.0);
                                    stack.push(a * b);
                                }
                                RpnOp::FMax => {
                                    let right = stack.pop().unwrap_or(f64::NAN);
                                    let left = stack.pop().unwrap_or(f64::NAN);
                                    stack.push(crate::rpn::finite_max(left, right));
                                }
                                RpnOp::Pick { depth } => {
                                    let d = depth as usize;
                                    let idx = stack.len().saturating_sub(1 + d);
                                    let v = stack.get(idx).copied().unwrap_or(0.0);
                                    stack.push(v);
                                }
                                RpnOp::Drop => {
                                    stack.pop();
                                }
                                RpnOp::Swap => {
                                    let len = stack.len();
                                    if len >= 2 {
                                        stack.swap(len - 1, len - 2);
                                    }
                                }
                                RpnOp::Loop {
                                    count: inner_count,
                                    body_len: inner_body_len,
                                } => {
                                    let inner_body_start = j + 1;
                                    let inner_body_end = inner_body_start + inner_body_len as usize;
                                    for _ in 0..inner_count {
                                        let mut k = inner_body_start;
                                        while k < inner_body_end {
                                            match self.ops[k] {
                                                RpnOp::One => stack.push(1.0),
                                                RpnOp::Zero => stack.push(0.0),
                                                RpnOp::Var(id) => stack.push(ctx.get_var(id)),
                                                RpnOp::Const(id) => stack.push(ctx.get_const(id)),
                                                RpnOp::ContextVarIndexed { base } => {
                                                    let offset = stack.pop().unwrap_or(f64::NAN);
                                                    stack.push(
                                                        crate::rpn::context_index(base, offset)
                                                            .map_or(f64::NAN, |id| ctx.get_var(id)),
                                                    );
                                                }
                                                RpnOp::ContextConstIndexed { base } => {
                                                    let offset = stack.pop().unwrap_or(f64::NAN);
                                                    stack.push(
                                                        crate::rpn::context_index(base, offset)
                                                            .map_or(f64::NAN, |id| {
                                                                ctx.get_const(id)
                                                            }),
                                                    );
                                                }
                                                RpnOp::VarIndexed { base: _ } => {
                                                    let _offset = stack.pop().unwrap_or(0.0);
                                                    stack.push(f64::NAN);
                                                }
                                                RpnOp::StoreResult { slot: _ } => {
                                                    let _offset = stack.pop().unwrap_or(0.0);
                                                    let _value = stack.pop().unwrap_or(0.0);
                                                }
                                                RpnOp::Bml => {
                                                    let b = stack.pop().unwrap();
                                                    let a = stack.pop().unwrap();
                                                    stack.push(bml_domain::bml_base_op(a, b));
                                                }
                                                RpnOp::Dup => {
                                                    let v = *stack.last().unwrap();
                                                    stack.push(v);
                                                }
                                                RpnOp::FAdd => {
                                                    let b = stack.pop().unwrap_or(0.0);
                                                    let a = stack.pop().unwrap_or(0.0);
                                                    stack.push(a + b);
                                                }
                                                RpnOp::FMul => {
                                                    let b = stack.pop().unwrap_or(0.0);
                                                    let a = stack.pop().unwrap_or(0.0);
                                                    stack.push(a * b);
                                                }
                                                RpnOp::FMax => {
                                                    let right = stack.pop().unwrap_or(f64::NAN);
                                                    let left = stack.pop().unwrap_or(f64::NAN);
                                                    stack.push(crate::rpn::finite_max(left, right));
                                                }
                                                RpnOp::Pick { depth } => {
                                                    let d = depth as usize;
                                                    let idx = stack.len().saturating_sub(1 + d);
                                                    let v = stack.get(idx).copied().unwrap_or(0.0);
                                                    stack.push(v);
                                                }
                                                RpnOp::Drop => {
                                                    stack.pop();
                                                }
                                                RpnOp::Swap => {
                                                    let len = stack.len();
                                                    if len >= 2 {
                                                        stack.swap(len - 1, len - 2);
                                                    }
                                                }
                                                RpnOp::Loop { .. } => {
                                                    panic!("max 2 loop nesting levels");
                                                }
                                            }
                                            k += 1;
                                        }
                                    }
                                    j = inner_body_end;
                                    continue;
                                }
                            }
                            j += 1;
                        }
                    }
                    i = body_end;
                    continue;
                }
            }
            i += 1;
        }
    }
}

impl Default for Fragment {
    fn default() -> Self {
        Self::new()
    }
}

/// Grafo BML fragmentado (`.bmlgraph`).
///
/// Contiene una lista de fragmentos, cada uno bajo el umbral de caché
/// objetivo. El runtime ejecuta los fragmentos en orden.
#[derive(Debug, Clone)]
pub struct BmlGraph {
    /// Constants owned by the graph, serialized in format v2.
    pub const_pool: Vec<f64>,
    /// Fragmentos del grafo.
    pub fragments: Vec<Fragment>,
    /// Umbral de caché usado (en bytes).
    pub threshold: usize,
}

impl BmlGraph {
    /// Crea un `BmlGraph` vacío con el umbral dado.
    pub fn new(threshold: usize) -> Self {
        Self {
            fragments: Vec::new(),
            const_pool: Vec::new(),
            threshold,
        }
    }

    /// Número de fragmentos.
    pub fn num_fragments(&self) -> usize {
        self.fragments.len()
    }

    /// Tamaño total del grafo en bytes.
    pub fn total_byte_size(&self) -> usize {
        self.fragments.iter().map(|f| f.byte_size()).sum()
    }

    /// Verifica que todos los fragmentos están bajo el umbral.
    pub fn all_fragments_under_threshold(&self) -> bool {
        self.fragments
            .iter()
            .all(|f| f.byte_size() <= self.threshold)
    }

    /// Evalúa el grafo completo ejecutando los fragmentos en orden.
    ///
    /// La pila se mantiene entre fragmentos.
    pub fn evaluate(&self, x: f64) -> f64 {
        let mut stack: Vec<f64> = Vec::new();
        let indexed = self
            .fragments
            .iter()
            .any(|f| crate::rpn::uses_counter_loops(&f.ops));
        for fragment in &self.fragments {
            let inputs = [x];
            let context = bml_domain::EvalContext::new(&inputs, &self.const_pool);
            if indexed {
                if crate::rpn::evaluate_indexed_ops(&fragment.ops, &mut stack, &context, 0).is_err()
                {
                    return f64::NAN;
                }
            } else {
                fragment.evaluate_on_stack_with_ctx(&mut stack, &context);
            }
        }
        let _ = x;
        stack.pop().unwrap_or(f64::NAN)
    }

    /// Serializa el grafo a bytes (formato `.bmlgraph`).
    pub fn serialize(&self) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&BMLGRAPH_MAGIC.to_le_bytes());
        let version = if self
            .fragments
            .iter()
            .flat_map(|f| &f.ops)
            .any(|op| matches!(op, RpnOp::FMax))
        {
            BMLGRAPH_SELECTION_VERSION
        } else if self.fragments.iter().flat_map(|f| &f.ops).any(|op| {
            matches!(
                op,
                RpnOp::ContextVarIndexed { .. } | RpnOp::ContextConstIndexed { .. }
            )
        }) {
            BMLGRAPH_CONTEXT_VERSION
        } else {
            BMLGRAPH_VERSION
        };
        bytes.extend_from_slice(&version.to_le_bytes());
        bytes.extend_from_slice(&(self.fragments.len() as u32).to_le_bytes());
        for fragment in &self.fragments {
            bytes.extend_from_slice(&(fragment.ops.len() as u32).to_le_bytes());
            for op in &fragment.ops {
                match op {
                    RpnOp::One => bytes.push(0),
                    RpnOp::Zero => bytes.push(6),
                    RpnOp::Bml => bytes.push(1),
                    RpnOp::Dup => bytes.push(2),
                    RpnOp::Loop { count, body_len } => {
                        bytes.push(3);
                        bytes.extend_from_slice(&count.to_le_bytes());
                        bytes.extend_from_slice(&body_len.to_le_bytes());
                    }
                    RpnOp::Var(id) => {
                        bytes.push(4);
                        bytes.extend_from_slice(&id.to_le_bytes());
                    }
                    RpnOp::Const(id) => {
                        bytes.push(5);
                        bytes.extend_from_slice(&id.to_le_bytes());
                    }
                    RpnOp::VarIndexed { base } => {
                        bytes.push(7);
                        bytes.extend_from_slice(&base.to_le_bytes());
                    }
                    RpnOp::StoreResult { slot } => {
                        bytes.push(8);
                        bytes.extend_from_slice(&slot.to_le_bytes());
                    }
                    RpnOp::FAdd => bytes.push(9),
                    RpnOp::FMul => bytes.push(10),
                    RpnOp::FMax => bytes.push(16),
                    RpnOp::Pick { depth } => {
                        bytes.push(11);
                        bytes.extend_from_slice(&depth.to_le_bytes());
                    }
                    RpnOp::Drop => bytes.push(12),
                    RpnOp::Swap => bytes.push(13),
                    RpnOp::ContextVarIndexed { base } => {
                        bytes.push(14);
                        bytes.extend_from_slice(&base.to_le_bytes());
                    }
                    RpnOp::ContextConstIndexed { base } => {
                        bytes.push(15);
                        bytes.extend_from_slice(&base.to_le_bytes());
                    }
                }
            }
        }
        bytes.extend_from_slice(&(self.const_pool.len() as u64).to_le_bytes());
        for value in &self.const_pool {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    /// Deserializa un grafo desde bytes (formato `.bmlgraph`).
    pub fn deserialize(bytes: &[u8], threshold: usize) -> Result<Self, String> {
        Self::deserialize_with_limits(bytes, threshold, usize::MAX, usize::MAX, usize::MAX)
    }

    /// Decode with explicit allocation-count bounds before growing vectors.
    pub fn deserialize_with_limits(
        bytes: &[u8],
        threshold: usize,
        max_fragments: usize,
        max_ops: usize,
        max_constants: usize,
    ) -> Result<Self, String> {
        if bytes.len() < 12 {
            return Err("archivo demasiado pequeño".to_string());
        }
        let magic = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
        if magic != BMLGRAPH_MAGIC {
            return Err(format!("magic inválido: 0x{magic:08X}"));
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if !(1..=BMLGRAPH_SELECTION_VERSION).contains(&version) {
            return Err(format!("versión no soportada: {version}"));
        }
        let num_fragments = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        if num_fragments > max_fragments {
            return Err("fragment budget exceeded".into());
        }
        let mut total_ops = 0usize;
        let mut offset = 12;
        let mut fragments = Vec::new();
        for _ in 0..num_fragments {
            if offset + 4 > bytes.len() {
                return Err("offset fuera de rango leyendo tamaño de fragmento".to_string());
            }
            let num_ops =
                u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
            total_ops = total_ops
                .checked_add(num_ops)
                .ok_or("opcode count overflow")?;
            if total_ops > max_ops {
                return Err("opcode budget exceeded".into());
            }
            offset += 4;
            let mut ops = Vec::new();
            for _ in 0..num_ops {
                if offset >= bytes.len() {
                    return Err("offset fuera de rango leyendo op".to_string());
                }
                let tag = bytes[offset];
                offset += 1;
                let op = match tag {
                    0 => RpnOp::One,
                    1 => RpnOp::Bml,
                    2 => RpnOp::Dup,
                    3 => {
                        if offset + 8 > bytes.len() {
                            return Err("offset fuera de rango leyendo Loop".to_string());
                        }
                        let count =
                            u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
                        offset += 4;
                        let body_len =
                            u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
                        offset += 4;
                        RpnOp::Loop { count, body_len }
                    }
                    4 => {
                        if offset + 4 > bytes.len() {
                            return Err("offset fuera de rango leyendo Var".to_string());
                        }
                        let id = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
                        offset += 4;
                        RpnOp::Var(id)
                    }
                    6 => RpnOp::Zero,
                    5 => {
                        if offset + 4 > bytes.len() {
                            return Err("offset fuera de rango leyendo Const".to_string());
                        }
                        let id = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
                        offset += 4;
                        RpnOp::Const(id)
                    }
                    7 => {
                        if offset + 4 > bytes.len() {
                            return Err("offset fuera de rango leyendo VarIndexed".to_string());
                        }
                        let base =
                            u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
                        offset += 4;
                        RpnOp::VarIndexed { base }
                    }
                    8 => {
                        if offset + 4 > bytes.len() {
                            return Err("offset fuera de rango leyendo StoreResult".to_string());
                        }
                        let slot =
                            u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
                        offset += 4;
                        RpnOp::StoreResult { slot }
                    }
                    9 => RpnOp::FAdd,
                    10 => RpnOp::FMul,
                    16 if version >= BMLGRAPH_SELECTION_VERSION => RpnOp::FMax,
                    11 => {
                        if offset + 4 > bytes.len() {
                            return Err("offset fuera de rango leyendo Pick".to_string());
                        }
                        let depth =
                            u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
                        offset += 4;
                        RpnOp::Pick { depth }
                    }
                    12 => RpnOp::Drop,
                    13 => RpnOp::Swap,
                    14 | 15 if version >= BMLGRAPH_CONTEXT_VERSION => {
                        let end = offset
                            .checked_add(4)
                            .ok_or("context index range overflow")?;
                        let encoded = bytes.get(offset..end).ok_or("truncated context index")?;
                        let base = u32::from_le_bytes(encoded.try_into().unwrap());
                        offset = end;
                        if tag == 14 {
                            RpnOp::ContextVarIndexed { base }
                        } else {
                            RpnOp::ContextConstIndexed { base }
                        }
                    }
                    _ => return Err(format!("tag desconocido: {tag}")),
                };
                ops.push(op);
            }
            fragments.push(Fragment { ops });
        }
        let mut const_pool = Vec::new();
        if version >= 2 {
            let end = offset.checked_add(8).ok_or("pool length overflow")?;
            let count_bytes = bytes
                .get(offset..end)
                .ok_or("missing constant pool length")?;
            let count = usize::try_from(u64::from_le_bytes(count_bytes.try_into().unwrap()))
                .map_err(|_| "pool length overflow")?;
            if count > max_constants {
                return Err("constant pool budget exceeded".into());
            }
            offset = end;
            let pool_size = count.checked_mul(8).ok_or("pool size overflow")?;
            let end = offset.checked_add(pool_size).ok_or("pool range overflow")?;
            let pool_bytes = bytes.get(offset..end).ok_or("truncated constant pool")?;
            const_pool.extend(
                pool_bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|b| f64::from_le_bytes(*b)),
            );
            offset = end;
        }
        if offset != bytes.len() {
            return Err("trailing graph bytes".into());
        }
        Ok(Self {
            fragments,
            threshold,
            const_pool,
        })
    }
}

/// Particiona un programa RPN en fragmentos bajo el umbral de caché.
///
/// Recorre las operaciones del programa y las agrupa en fragmentos
/// cuyo tamaño en bytes no supere `threshold`. Las operaciones no se
/// parten: una operación va entera en un fragmento.
///
/// # Argumentos
///
/// - `program`: El programa RPN a particionar.
/// - `threshold`: Tamaño máximo de cada fragmento en bytes.
///
/// # Retorna
///
/// Un [`BmlGraph`] con los fragmentos.
pub fn fragment_program(program: &RpnProgram, threshold: usize) -> BmlGraph {
    let mut graph = BmlGraph::new(threshold);
    graph.const_pool.clone_from(&program.const_pool);
    let mut current = Fragment::new();
    let op_size = std::mem::size_of::<RpnOp>();

    for &op in &program.ops {
        if current.byte_size() + op_size > threshold && !current.is_empty() {
            // El fragmento actual está lleno; cerrarlo y empezar uno nuevo.
            graph
                .fragments
                .push(std::mem::replace(&mut current, Fragment::new()));
        }
        current.push(op);
    }

    // Empujar el último fragmento si no está vacío.
    if !current.is_empty() {
        graph.fragments.push(current);
    }

    graph
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{linearize, HashConsRegistry};
    use proptest::prelude::*;

    fn build_program(n_ops: usize) -> RpnProgram {
        let mut reg = HashConsRegistry::new();
        let one = reg.one();
        let two = reg.bml(one, one);
        let mut node = two;
        let iterations = n_ops / 3;
        for _ in 0..iterations {
            node = reg.bml(node, two);
        }
        let soa = reg.into_soa();
        linearize(&soa, node)
    }

    #[test]
    fn fragment_small_program() {
        // Programa pequeño: cabe en un solo fragmento
        let program = build_program(100);
        let graph = fragment_program(&program, DEFAULT_L1_THRESHOLD);
        assert_eq!(graph.num_fragments(), 1);
        assert!(graph.all_fragments_under_threshold());
    }

    #[test]
    fn fragment_large_program() {
        // Programa grande: debe partirse en múltiples fragmentos.
        // Limitado a 10K ops para evitar stack overflow en linearize (recursivo).
        let program = build_program(10_000);
        let graph = fragment_program(&program, DEFAULT_L1_THRESHOLD);
        assert!(
            graph.num_fragments() > 1,
            "debería tener múltiples fragmentos"
        );
        assert!(
            graph.all_fragments_under_threshold(),
            "todos los fragmentos deben estar bajo el umbral"
        );
    }

    #[test]
    fn fragment_preserves_evaluation() {
        // La evaluación del grafo fragmentado debe coincidir con la del programa original.
        let program = build_program(1000);
        let graph = fragment_program(&program, DEFAULT_L1_THRESHOLD);
        let original_val = program.evaluate();
        let fragmented_val = graph.evaluate(0.0);
        assert_eq!(
            original_val.to_bits(),
            fragmented_val.to_bits(),
            "evaluación fragmentada {fragmented_val} != original {original_val}"
        );
    }

    #[test]
    fn fragment_threshold_configurable() {
        // Con umbral L3 (1 MB), un programa de 10K ops cabe en un solo fragmento.
        // Limitado para evitar stack overflow en linearize.
        let program = build_program(10_000);
        let graph = fragment_program(&program, L3_THRESHOLD);
        assert_eq!(graph.num_fragments(), 1, "debería caber en un fragmento L3");
        assert!(graph.all_fragments_under_threshold());
    }

    #[test]
    fn fragment_small_threshold() {
        // Con umbral muy pequeño, cada fragmento tiene pocas ops.
        // RpnOp ahora pesa 12 bytes (enum con Loop), así que usamos 24 bytes.
        let program = build_program(1000);
        let graph = fragment_program(&program, 24);
        assert!(graph.num_fragments() > 1);
        assert!(graph.all_fragments_under_threshold());
    }

    #[test]
    fn serialize_deserialize_roundtrip() {
        let program = build_program(1000);
        let graph = fragment_program(&program, DEFAULT_L1_THRESHOLD);
        let bytes = graph.serialize();
        let restored = BmlGraph::deserialize(&bytes, DEFAULT_L1_THRESHOLD).unwrap();
        assert_eq!(graph.fragments.len(), restored.fragments.len());
        for (a, b) in graph.fragments.iter().zip(restored.fragments.iter()) {
            assert_eq!(a.ops, b.ops);
        }
        // La evaluación debe coincidir
        assert_eq!(
            graph.evaluate(0.0).to_bits(),
            restored.evaluate(0.0).to_bits()
        );
    }

    #[test]
    fn deserialize_rejects_bad_magic() {
        let bytes = [0xDE, 0xAD, 0xBE, 0xEF, 1, 0, 0, 0, 0, 0, 0, 0];
        let result = BmlGraph::deserialize(&bytes, DEFAULT_L1_THRESHOLD);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("magic"));
    }

    #[test]
    fn bmlgraph_magic_value() {
        // "BMLG" en little-endian
        assert_eq!(BMLGRAPH_MAGIC, 0x4C4D4247);
    }

    #[test]
    fn empty_program_produces_empty_graph() {
        let program = RpnProgram::new();
        let graph = fragment_program(&program, DEFAULT_L1_THRESHOLD);
        assert_eq!(graph.num_fragments(), 0);
    }

    /// Propiedad: todos los fragmentos están bajo el umbral.
    proptest! {
        #[test]
        fn proptest_all_fragments_under_threshold(
            n_ops in 10u32..10000,
            threshold in 24u32..65536,
        ) {
            let program = build_program(n_ops as usize);
            let graph = fragment_program(&program, threshold as usize);
            prop_assert!(graph.all_fragments_under_threshold(),
                "fragmento excede umbral: threshold={threshold}");
        }
    }

    /// Propiedad: la evaluación fragmentada coincide con la original.
    #[allow(unused_doc_comments)]
    proptest! {
        #[test]
        fn proptest_fragment_preserves_evaluation(
            n_ops in 10u32..5000,
        ) {
            let program = build_program(n_ops as usize);
            let graph = fragment_program(&program, DEFAULT_L1_THRESHOLD);
            let original = program.evaluate();
            let fragmented = graph.evaluate(0.0);
            if original.is_finite() && fragmented.is_finite() {
                prop_assert!((original - fragmented).abs() < 1e-6);
            } else {
                prop_assert_eq!(original.to_bits(), fragmented.to_bits());
            }
        }
    }
}

#[cfg(test)]
mod wave9_tests {
    use super::*;

    #[test]
    fn context_indexed_opcodes_require_context_version_and_allow_higher_versions() {
        let graph = BmlGraph {
            fragments: vec![Fragment {
                ops: vec![
                    RpnOp::Zero,
                    RpnOp::ContextVarIndexed { base: 3 },
                    RpnOp::Zero,
                    RpnOp::ContextConstIndexed { base: 5 },
                    RpnOp::FAdd,
                ],
            }],
            const_pool: vec![],
            threshold: 0,
        };
        let bytes = graph.serialize();
        assert_eq!(&bytes[4..8], &BMLGRAPH_CONTEXT_VERSION.to_le_bytes());
        let decoded = BmlGraph::deserialize(&bytes, 0).unwrap();
        assert_eq!(decoded.fragments[0].ops, graph.fragments[0].ops);

        // Higher version (selection version) must still accept opcodes 14 and 15.
        let mut higher = bytes.clone();
        higher[4..8].copy_from_slice(&BMLGRAPH_SELECTION_VERSION.to_le_bytes());
        let decoded_higher = BmlGraph::deserialize(&higher, 0).unwrap();
        assert_eq!(decoded_higher.fragments[0].ops, graph.fragments[0].ops);

        // Version below BMLGRAPH_CONTEXT_VERSION must reject opcodes 14 and 15.
        let mut older = bytes;
        older[4..8].copy_from_slice(&(BMLGRAPH_CONTEXT_VERSION - 1).to_le_bytes());
        assert!(BmlGraph::deserialize(&older, 0)
            .unwrap_err()
            .contains("tag desconocido"));
    }
}
