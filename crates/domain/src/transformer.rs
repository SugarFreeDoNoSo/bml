//! `BMLTransformer`: traduce operaciones estándar a la gramática BML.
//!
//! El transformer toma operaciones estándar (`+`, `-`, `*`, `/`, `pow`,
//! `exp2`, `log2`) y las traduce puramente a la gramática recursiva BML
//! `S -> 1 | BML(S, S)` usando solo el operador [`crate::bml`] y la
//! constante [`crate::operator::ONE`].
//!
//! # Identidades conocidas (base 2)
//!
//! - `2 = bml(1, 1)` (constante fundamental)
//! - `2^x = bml(x, 1)` (exponencial en base 2)
//! - `log2(x) = bml(1, bml(bml(1, x), 1))` (logaritmo en base 2)
//!
//! # Contrato numérico
//!
//! Las identidades f64 pueden perder precisión, desbordarse o producir NaN
//! fuera de su dominio. sub requiere minuendo positivo; mul, div y recip
//! operandos positivos; pow requiere x > 1, y > 0. Las expansiones
//! neg_real, scale_signed y mul_signed admiten signos sin introducir log2(0),
//! pero siguen sujetas al rango y la precisión de sus intermedios. neg
//! conserva la convención IEEE heredada con infinitos intermedios. No se garantiza aceleración frente a operaciones nativas.

use crate::ast::NodeId;
use crate::soa::NodeSoA;

mod operations;
pub use operations::OperationBuildError;
mod bounded;
pub use bounded::{BoundedBuildError, BoundedRmsConfig};
mod bounded_ops;
pub use bounded_ops::BoundedOpConfig;

/// Traductor de operaciones estándar a la gramática BML.
///
/// Mantiene un [`NodeSoA`] interno donde va agregando los nodos generados.
/// Cada método retorna el `NodeId` de la raíz del sub-árbol generado.
pub struct BMLTransformer {
    soa: NodeSoA,
}

impl BMLTransformer {
    /// Crea un transformer vacío.
    pub fn new() -> Self {
        Self {
            soa: NodeSoA::new(),
        }
    }

    /// Crea un transformer con capacidad inicial.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            soa: NodeSoA::with_capacity(capacity),
        }
    }

    /// Acceso de solo lectura al grafo SoA construido.
    pub fn soa(&self) -> &NodeSoA {
        &self.soa
    }

    /// Consume el transformer y retorna el grafo SoA.
    pub fn into_soa(self) -> NodeSoA {
        self.soa
    }

    // =====================================================================
    // Primitivas BML
    // =====================================================================

    /// Agrega la constante `1` al grafo y retorna su `NodeId`.
    pub fn one(&mut self) -> NodeId {
        self.soa.push_one()
    }

    /// Adds a variable resolved from EvalContext inputs.
    pub fn var(&mut self, id: crate::ast::VarId) -> NodeId {
        self.soa.push_var(id)
    }

    /// Add a Const reference to an explicitly supplied external constant pool.
    ///
    /// This does not append an owned value. Do not mix external references with
    /// [`Self::constant`] unless the caller deliberately provides a compatible
    /// complete index namespace. The evaluator must check the external bounds.
    pub fn external_constant(&mut self, id: crate::ConstId) -> NodeId {
        self.soa.push_const(id)
    }

    /// Add an arbitrary value to the owned constant pool and return its node.
    ///
    /// Evaluation must use `soa().const_pool` as its constant context. This is
    /// the extended legacy AST, not a pure symbolic closed term.
    pub fn constant(&mut self, value: f64) -> NodeId {
        let id = self.soa.const_pool.len() as crate::ConstId;
        self.soa.const_pool.push(value);
        self.soa.push_const(id)
    }

    /// Agrega `BML(left, right)` al grafo y retorna su `NodeId`.
    pub fn bml(&mut self, left: NodeId, right: NodeId) -> NodeId {
        self.soa.push_bml(left, right)
    }

    // =====================================================================
    // Identidades verificadas (base 2)
    // =====================================================================

    /// `2 = bml(1, 1)`.
    ///
    /// La constante fundamental en base 2 (análogo de `e = eml(1, 1)`).
    pub fn two(&mut self) -> NodeId {
        let one = self.one();
        let one2 = self.one();
        self.bml(one, one2)
    }

    /// `2^x = bml(x, 1)`.
    ///
    /// Exponencial en base 2. Aquí `x` es un `NodeId` que debe evaluar
    /// al exponente deseado.
    pub fn exp2(&mut self, x: NodeId) -> NodeId {
        let one = self.one();
        self.bml(x, one)
    }

    /// `log2(x) = bml(1, bml(bml(1, x), 1))`.
    ///
    /// Logaritmo en base 2. Verificación:
    /// - `bml(1, x) = 2 - log2(x)`
    /// - `bml(bml(1, x), 1) = 2^(2 - log2(x)) = 4/x` (en potencias de 2)
    /// - `bml(1, 4/x) = 2 - log2(4/x) = 2 - (2 - log2(x)) = log2(x)`
    pub fn log2(&mut self, x: NodeId) -> NodeId {
        let one = self.one();
        let one2 = self.one();
        let one3 = self.one();
        let inner = self.bml(one, x); // 2 - log2(x)
        let inner2 = self.bml(inner, one2); // 2^(2 - log2(x)) = 4/x
        self.bml(one3, inner2) // 2 - log2(4/x) = log2(x)
    }

    // =====================================================================
    // Operaciones estándar (derivadas del Supplementary Information del paper)
    // =====================================================================
    //
    // Cadena de reconstrucción (Supplementary Information, Sect. 2.5):
    //
    //   exp2(z) = bml(z, 1)                    [Lemma 1]
    //   log2(x) = bml(1, bml(bml(1, x), 1))    [Lemma 2]
    //   x - y   = bml(log2(x), exp2(y))        [Lemma 3]
    //   -x      = q - p (neg_real), with p = 2^x and q = p - x > 0
    //   x + y   = p - (q - y), with the same positive p and q
    //   1/x     = exp2(-log2(x)) = exp2(neg(log2(x)))
    //   x * y   = exp2(log2(x) + log2(y)) = exp2(add(log2(x), log2(y)))
    //   x / y   = x * (1/y) = mul(x, recip(y))
    //   x^y     = exp2(y * log2(x)) = exp2(mul(y, log2(x)))
    //
    // Excepto neg (convención IEEE heredada), las identidades usan
    // argumentos positivos para cada logaritmo.
    // Sus intermedios pueden perder precisión o exceder el rango f64.

    /// `x - y = bml(log2(x), exp2(y))`.
    ///
    /// Requiere `x > 0` (para que `log2(x)` esté definido en los reales).
    /// Identidad del Lemma 3 del Supplementary Information.
    pub fn sub(&mut self, x: NodeId, y: NodeId) -> NodeId {
        let log2_x = self.log2(x); // log2(x)
        let exp2_y = self.exp2(y); // exp2(y) = 2^y
        self.bml(log2_x, exp2_y) // 2^log2(x) - log2(2^y) = x - y
    }

    /// Legacy IEEE negation using `log2(0) = -inf` as an intermediate.
    ///
    /// Retained for compatibility with existing reciprocal/power expansions.
    /// Use [`Self::neg_real`] when every intermediate must be finite, subject
    /// to its narrower numerical range.
    pub fn neg(&mut self, x: NodeId) -> NodeId {
        let one = self.one();
        let zero = self.log2(one);
        let neg_zero = self.log2(zero);
        let exp2_x = self.exp2(x);
        self.bml(neg_zero, exp2_x)
    }

    /// Build real negation without introducing `log2(0)` or infinity.
    ///
    /// For `p = 2^x` and `q = p - x > 0`, `-x = q - p`.
    /// Intermediate range and cancellation still limit f64 evaluation.
    pub fn neg_real(&mut self, x: NodeId) -> NodeId {
        let p = self.exp2(x);
        let q = self.bml(x, p);
        self.sub(q, p)
    }

    /// Multiply a signed value by a strictly positive value in the BML basis.
    ///
    /// With `p = 2^x` and `q = p - x > 0`, `x*y = p*y - q*y`.
    /// This is a real identity, not an IEEE multiplication replacement:
    /// intermediate overflow, underflow and cancellation remain possible.
    pub fn scale_signed(&mut self, x: NodeId, positive_y: NodeId) -> NodeId {
        let p = self.exp2(x);
        let q = self.bml(x, p);
        let left = self.mul(p, positive_y);
        let right = self.mul(q, positive_y);
        self.sub(left, right)
    }

    /// Multiply two signed values, including zero, using only BML nodes.
    ///
    /// Write `x = p-q` and `y = r-s`, where all four components are
    /// strictly positive. The result is `(p*r + q*s) - (p*s + q*r)`.
    /// Every positive product uses [`Self::mul`]. Finite intermediates and
    /// sufficient precision are required; this expansion does not promise
    /// the range, rounding or signed-zero behavior of native multiplication.
    pub fn mul_signed(&mut self, x: NodeId, y: NodeId) -> NodeId {
        let p = self.exp2(x);
        let q = self.bml(x, p);
        let r = self.exp2(y);
        let s = self.bml(y, r);
        let pr = self.mul(p, r);
        let qs = self.mul(q, s);
        let ps = self.mul(p, s);
        let qr = self.mul(q, r);
        let positive = self.add(pr, qs);
        let negative = self.add(ps, qr);
        self.sub(positive, negative)
    }

    /// Signed addition with positive minuends only.
    ///
    /// With p = 2^x and q = p - x > 0, x + y = p - (q - y).
    /// Unlike sub(x, neg(y)), this accepts x <= 0. Intermediates must remain
    /// representable. It is not a stable replacement for native f64 addition.
    pub fn add(&mut self, x: NodeId, y: NodeId) -> NodeId {
        let p = self.exp2(x);
        let q = self.bml(x, p);
        let remainder = self.sub(q, y);
        self.sub(p, remainder)
    }

    /// `1/x = exp2(-log2(x)) = exp2(neg(log2(x)))`.
    ///
    /// Requiere `x > 0`.
    pub fn recip(&mut self, x: NodeId) -> NodeId {
        let log2_x = self.log2(x); // log2(x)
        let neg_log2_x = self.neg(log2_x); // -log2(x)
        self.exp2(neg_log2_x) // 2^(-log2(x)) = 1/x
    }

    /// `x * y = exp2(log2(x) + log2(y)) = exp2(add(log2(x), log2(y)))`.
    ///
    /// Requiere `x > 0` y `y > 0`.
    pub fn mul(&mut self, x: NodeId, y: NodeId) -> NodeId {
        let log2_x = self.log2(x); // log2(x)
        let log2_y = self.log2(y); // log2(y)
        let sum = self.add(log2_x, log2_y); // log2(x) + log2(y)
        self.exp2(sum) // 2^(log2(x) + log2(y)) = x * y
    }

    /// `x / y = x * (1/y) = mul(x, recip(y))`.
    ///
    /// Requiere `x > 0` y `y > 0`.
    pub fn div(&mut self, x: NodeId, y: NodeId) -> NodeId {
        let recip_y = self.recip(y); // 1/y
        self.mul(x, recip_y) // x * (1/y) = x / y
    }

    /// `x^y = exp2(y * log2(x)) = exp2(mul(y, log2(x)))`.
    ///
    /// Esta expansión requiere x > 1 e y > 0: mul recibe y y log2(x),
    /// ambos positivos. Los intermedios también deben ser representables.
    pub fn pow(&mut self, x: NodeId, y: NodeId) -> NodeId {
        let log2_x = self.log2(x); // log2(x)
        let product = self.mul(y, log2_x); // y * log2(x)
        self.exp2(product) // 2^(y * log2(x)) = x^y
    }
}

impl Default for BMLTransformer {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::evaluate;
    use crate::ast::EvalContext;
    use crate::ast::Node;
    use crate::operator::ONE;

    #[test]
    fn two_equals_2() {
        let mut t = BMLTransformer::new();
        let root = t.two();
        let soa = t.into_soa();
        let nodes: Vec<Node> = (0..soa.len() as NodeId).map(|i| soa.get(i)).collect();
        assert!((evaluate(&nodes, root, &EvalContext::new(&[], &[])) - 2.0).abs() < 1e-12);
    }

    #[test]
    fn exp2_of_3_is_8() {
        // 2^3 = 8
        // Para obtener 3, usamos bml(2, 2) = 2^2 - log2(2) = 4 - 1 = 3.
        let mut t = BMLTransformer::new();
        let two = t.two(); // 2
        let two2 = t.two(); // 2
        let three = t.bml(two, two2); // bml(2, 2) = 3
        let exp = t.exp2(three); // 2^3 = 8
        let soa = t.into_soa();
        let nodes: Vec<Node> = (0..soa.len() as NodeId).map(|i| soa.get(i)).collect();
        assert!((evaluate(&nodes, exp, &EvalContext::new(&[], &[])) - 8.0).abs() < 1e-9);
    }

    #[test]
    fn log2_of_8_is_3() {
        // log2(8) = 3 (con f64 la identidad funciona para cualquier x > 0)
        let mut t = BMLTransformer::new();
        let two = t.two();
        let two2 = t.two();
        let three = t.bml(two, two2); // 3
        let eight = t.exp2(three); // 8
        let log = t.log2(eight); // log2(8) = 3
        let soa = t.into_soa();
        let nodes: Vec<Node> = (0..soa.len() as NodeId).map(|i| soa.get(i)).collect();
        assert!((evaluate(&nodes, log, &EvalContext::new(&[], &[])) - 3.0).abs() < 1e-9);
    }

    #[test]
    fn log2_of_power_of_2() {
        // log2(2^k) = k. Construimos 2^k como exp2(k_node), donde k_node
        // se obtiene manualmente para k pequenos (sin `add` disponible):
        //   k=1: 1
        //   k=2: 2 = bml(1,1)
        //   k=3: 3 = bml(2, 2) = 2^2 - log2(2) = 4 - 1 = 3
        //   k=4: 4 = bml(2, 1) = 2^2 - 0 = 4
        type Case = (f64, Box<dyn Fn(&mut BMLTransformer) -> NodeId>);
        let cases: Vec<Case> = vec![
            (1.0, Box::new(|t| t.one())),
            (2.0, Box::new(|t| t.two())),
            (
                3.0,
                Box::new(|t| {
                    let two = t.two();
                    let two2 = t.two();
                    t.bml(two, two2)
                }),
            ),
            (
                4.0,
                Box::new(|t| {
                    let two = t.two();
                    t.exp2(two)
                }),
            ),
        ];
        for (k, build_k) in cases {
            let mut t = BMLTransformer::new();
            let k_node = build_k(&mut t);
            let pow = t.exp2(k_node); // 2^k
            let log = t.log2(pow); // log2(2^k) = k
            let soa = t.into_soa();
            let nodes: Vec<Node> = (0..soa.len() as NodeId).map(|i| soa.get(i)).collect();
            let result = evaluate(&nodes, log, &EvalContext::new(&[], &[]));
            assert!(
                (result - k).abs() < 1e-9,
                "log2(2^{k}) = {result}, expected {k}"
            );
        }
    }

    #[test]
    fn transformer_preserves_grammar() {
        // Verificamos que todos los nodos generados son One o Bml
        let mut t = BMLTransformer::new();
        let _ = t.two();
        let one = t.one();
        let _ = t.exp2(one);
        let one2 = t.one();
        let _ = t.log2(one2);
        let soa = t.into_soa();
        for i in 0..soa.len() as NodeId {
            let node = soa.get(i);
            assert!(node.is_one() || node.is_bml(), "nodo {i} no es One ni Bml");
        }
    }

    #[test]
    fn one_evaluates_to_one() {
        let mut t = BMLTransformer::new();
        let one = t.one();
        let soa = t.into_soa();
        let nodes: Vec<Node> = (0..soa.len() as NodeId).map(|i| soa.get(i)).collect();
        assert_eq!(evaluate(&nodes, one, &EvalContext::new(&[], &[])), ONE);
    }

    // =====================================================================
    // Tests de operaciones aritméticas (Supplementary Information, Sect. 2.5)
    // =====================================================================

    /// Helper: evalúa un nodo del transformer.
    fn eval_node(t: BMLTransformer, root: NodeId) -> f64 {
        let soa = t.into_soa();
        let nodes: Vec<Node> = (0..soa.len() as NodeId).map(|i| soa.get(i)).collect();
        evaluate(&nodes, root, &EvalContext::new(&[], &[]))
    }

    #[test]
    fn sub_works() {
        // x - y = bml(log2(x), exp2(y))
        // 8 - 3 = 5
        let mut t = BMLTransformer::new();
        let two = t.two();
        let two2 = t.two();
        let three = t.bml(two, two2); // 3
        let two3 = t.two();
        let two4 = t.two();
        let three2 = t.bml(two3, two4); // 3
        let eight = t.exp2(three); // 8
        let result = t.sub(eight, three2); // 8 - 3 = 5
        let val = eval_node(t, result);
        assert!((val - 5.0).abs() < 1e-9, "sub(8,3) = {val}, expected 5");
    }

    #[test]
    fn neg_works() {
        // -x = 0 - x = bml(log2(0), exp2(x))
        // -3 = -3
        let mut t = BMLTransformer::new();
        let two = t.two();
        let two2 = t.two();
        let three = t.bml(two, two2); // 3
        let result = t.neg(three); // -3
        let val = eval_node(t, result);
        assert!((val - (-3.0)).abs() < 1e-9, "neg(3) = {val}, expected -3");
    }

    #[test]
    fn add_works() {
        // x + y = x - (-y) = sub(x, neg(y))
        // 5 + 3 = 8
        let mut t = BMLTransformer::new();
        let two = t.two();
        let two2 = t.two();
        let three = t.bml(two, two2); // 3
        let two3 = t.two();
        let two4 = t.two();
        let three2 = t.bml(two3, two4); // 3
        let two5 = t.two();
        let two6 = t.two();
        let three3 = t.bml(two5, two6); // 3
        let eight = t.exp2(three); // 8
        let five = t.sub(eight, three2); // 8 - 3 = 5
        let result = t.add(five, three3); // 5 + 3 = 8
        let val = eval_node(t, result);
        assert!((val - 8.0).abs() < 1e-9, "add(5,3) = {val}, expected 8");
    }

    #[test]
    fn recip_works() {
        // 1/x = exp2(-log2(x))
        // 1/4 = 0.25
        let mut t = BMLTransformer::new();
        let two = t.two();
        let four = t.exp2(two); // 4
        let result = t.recip(four); // 1/4 = 0.25
        let val = eval_node(t, result);
        assert!((val - 0.25).abs() < 1e-9, "recip(4) = {val}, expected 0.25");
    }

    #[test]
    fn mul_works() {
        // x * y = exp2(log2(x) + log2(y))
        // 3 * 4 = 12
        let mut t = BMLTransformer::new();
        let two = t.two();
        let two2 = t.two();
        let three = t.bml(two, two2); // 3
        let two3 = t.two();
        let four = t.exp2(two3); // 4
        let result = t.mul(three, four); // 3 * 4 = 12
        let val = eval_node(t, result);
        assert!((val - 12.0).abs() < 1e-9, "mul(3,4) = {val}, expected 12");
    }

    #[test]
    fn div_works() {
        // x / y = x * (1/y)
        // 12 / 4 = 3
        let mut t = BMLTransformer::new();
        let two = t.two();
        let two2 = t.two();
        let three = t.bml(two, two2); // 3
        let two3 = t.two();
        let four = t.exp2(two3); // 4
        let twelve = t.mul(three, four); // 12
        let result = t.div(twelve, four); // 12 / 4 = 3
        let val = eval_node(t, result);
        assert!((val - 3.0).abs() < 1e-9, "div(12,4) = {val}, expected 3");
    }

    #[test]
    fn pow_works() {
        // x^y = exp2(y * log2(x))
        // 2^3 = 8
        let mut t = BMLTransformer::new();
        let two = t.two(); // 2
        let two2 = t.two();
        let two3 = t.two();
        let three = t.bml(two2, two3); // 3
        let result = t.pow(two, three); // 2^3 = 8
        let val = eval_node(t, result);
        assert!((val - 8.0).abs() < 1e-9, "pow(2,3) = {val}, expected 8");
    }
}

#[cfg(test)]
mod wave8_tests {
    use super::*;
    use crate::ast::{evaluate, EvalContext, Node};

    #[test]
    fn constant_neg_neg_real_scale_signed_and_mul_signed_return_evaluated_nodes() {
        let mut t = BMLTransformer::default();
        let _pad0 = t.one();
        let _pad1 = t.one();
        let c = t.constant(3.25);
        assert!(c > 1);
        let x = t.var(0);
        let y = t.var(1);
        assert!(x > 1 && y > 1);
        let neg_x = t.neg(x);
        let neg_real_x = t.neg_real(x);
        let scaled = t.scale_signed(x, y);
        let prod = t.mul_signed(x, y);
        assert!(neg_x > 1 && neg_real_x > 1 && scaled > 1 && prod > 1);
        assert!(t.soa().len() > prod as usize);

        let soa = t.into_soa();
        let nodes: Vec<Node> = (0..soa.len() as NodeId).map(|i| soa.get(i)).collect();
        let ctx = EvalContext::new(&[-2.5, 3.0], &soa.const_pool);
        assert!((evaluate(&nodes, c, &ctx) - 3.25).abs() < 1e-12);
        assert!((evaluate(&nodes, neg_x, &ctx) - 2.5).abs() < 1e-12);
        assert!((evaluate(&nodes, neg_real_x, &ctx) - 2.5).abs() < 1e-12);
        assert!((evaluate(&nodes, scaled, &ctx) - (-7.5)).abs() < 1e-9);
        assert!((evaluate(&nodes, prod, &ctx) - (-7.5)).abs() < 1e-9);

        let zero_ctx = EvalContext::new(&[0.0, -2.5], &soa.const_pool);
        assert!(evaluate(&nodes, prod, &zero_ctx).abs() < 1e-9);

        let mut ext = BMLTransformer::with_capacity(8);
        let _e0 = ext.one();
        let _e1 = ext.one();
        let ec = ext.external_constant(1);
        assert!(ec > 1);
        assert_eq!(ext.soa().len(), 3);
        let esoa = ext.into_soa();
        let enodes: Vec<Node> = (0..esoa.len() as NodeId).map(|i| esoa.get(i)).collect();
        let ectx = EvalContext::new(&[], &[10.0, 42.5]);
        assert!((evaluate(&enodes, ec, &ectx) - 42.5).abs() < 1e-12);
    }
}
