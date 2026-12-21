use crate::exec::Exec;
use crate::kernel::{rows_products_impl, Job, RowBits};
use crate::problem::{Mats, Problem};

pub const FMA: bool = cfg!(target_feature = "fma");

pub trait Real:
    Copy
    + Send
    + Sync
    + Default
    + PartialEq
    + PartialOrd
    + std::fmt::Debug
    + 'static
    + std::ops::Add<Output = Self>
    + std::ops::Sub<Output = Self>
    + std::ops::Mul<Output = Self>
    + std::ops::Neg<Output = Self>
    + std::ops::AddAssign
{
    const ZERO: Self;
    const ONE: Self;
    fn of(v: f64) -> Self;
    fn f64(self) -> f64;
    fn madd(a: Self, b: Self, c: Self) -> Self;
    fn mats(p: &Problem) -> &Mats<Self>;
    #[allow(clippy::too_many_arguments)]
    fn rows_products(exec: &Exec, ld: usize, n: usize, inp: &[Self], in_stride: usize, in_off: usize, jobs: &mut [Job<Self>], sparse: bool,
        bits: Option<&RowBits>) -> u64;
}

impl Real for f32 {
    const ZERO: f32 = 0.0;
    const ONE: f32 = 1.0;
    #[inline(always)]
    fn of(v: f64) -> f32 {
        v as f32
    }
    #[inline(always)]
    fn f64(self) -> f64 {
        self as f64
    }
    #[inline(always)]
    fn madd(a: f32, b: f32, c: f32) -> f32 {
        #[cfg(target_feature = "fma")]
        {
            a.mul_add(b, c)
        }
        #[cfg(not(target_feature = "fma"))]
        {
            a * b + c
        }
    }
    fn mats(p: &Problem) -> &Mats<f32> {
        &p.m32
    }
    fn rows_products(exec: &Exec, ld: usize, n: usize, inp: &[f32], in_stride: usize, in_off: usize, jobs: &mut [Job<f32>], sparse: bool,
        bits: Option<&RowBits>) -> u64 {
        rows_products_impl::<f32, 6, 16, 64>(exec, ld, n, inp, in_stride, in_off, jobs, sparse, bits)
    }
}

impl Real for f64 {
    const ZERO: f64 = 0.0;
    const ONE: f64 = 1.0;
    #[inline(always)]
    fn of(v: f64) -> f64 {
        v
    }
    #[inline(always)]
    fn f64(self) -> f64 {
        self
    }
    #[inline(always)]
    fn madd(a: f64, b: f64, c: f64) -> f64 {
        #[cfg(target_feature = "fma")]
        {
            a.mul_add(b, c)
        }
        #[cfg(not(target_feature = "fma"))]
        {
            a * b + c
        }
    }
    fn mats(p: &Problem) -> &Mats<f64> {
        &p.m64
    }
    fn rows_products(exec: &Exec, ld: usize, n: usize, inp: &[f64], in_stride: usize, in_off: usize, jobs: &mut [Job<f64>], sparse: bool,
        bits: Option<&RowBits>) -> u64 {
        rows_products_impl::<f64, 6, 8, 32>(exec, ld, n, inp, in_stride, in_off, jobs, sparse, bits)
    }
}
