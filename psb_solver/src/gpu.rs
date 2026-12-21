use std::ffi::c_void;
use std::path::PathBuf;
use std::time::Instant;

use crate::dynamics::{batch_initial, bifurcate_batch, DynOpts};
use crate::exec::Exec;
use crate::problem::Problem;
use crate::setup::{finish, Eig, Setup, SetupOpts, Spectrum};

#[repr(C)]
struct PsbTables {
    n: i32,
    p: i32,
    ld: i32,
    nnz: i32,
    ltau: *const f32,
    ltau_t: *const f32,
    o_off: *const u32,
    o_idx: *const u32,
    o_val: *const f32,
    wlin: *const f32,
    ya: *const f32,
    ltau_out: *const f32,
    a2: f32,
    rr: f32,
}

#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryW(name: *const u16) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
    fn FreeLibrary(module: *mut c_void) -> i32;
}

type FnDevice = unsafe extern "C" fn(*mut u8, i32) -> i32;
type FnCreate = unsafe extern "C" fn(*const PsbTables, *mut u8, i32) -> *mut c_void;
type FnOption = unsafe extern "C" fn(*mut c_void, *const u8, i32) -> i32;
type FnRun = unsafe extern "C" fn(*mut c_void, i32, i32, f32, f32, *const f32, i32, *const f32, *const f32, *mut f32, *mut u32, *mut f64, *mut u8, i32) -> i32;
type FnFree = unsafe extern "C" fn(*mut c_void);
type FnSpectrum = unsafe extern "C" fn(*mut c_void, i32, f64, f64, *mut f64, *mut i32, *mut f64, *mut u8, i32) -> i32;

pub struct GpuLib {
    module: *mut c_void,
    create: FnCreate,
    option: FnOption,
    run: FnRun,
    free: FnFree,
    spectrum: FnSpectrum,
    pub device: String,
    pub path: PathBuf,
}

pub struct GpuCtx<'a> {
    lib: &'a GpuLib,
    ctx: *mut c_void,
    tc: std::cell::Cell<bool>,
    pub nspins: usize,
    pub upload_secs: f64,
}

pub struct GpuRun {
    pub x: Vec<f32>,
    pub active: Vec<u32>,
    pub total_secs: f64,
    pub upload_secs: f64,
    pub kernel_secs: f64,
    pub readback_secs: f64,
    pub gemm_variant: i32,
    pub skipped: f64,
    pub profile: [f64; 4],
}

fn cstr_buf(b: &[u8]) -> String {
    let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
    String::from_utf8_lossy(&b[..end]).to_string()
}

fn fail(msg: String) -> String {
    eprintln!("[psb_solver] ERROR gpu: {}", msg);
    msg
}

impl GpuLib {
    pub fn default_path() -> PathBuf {
        match std::env::var("PSB_GPU_DLL") {
            Ok(p) => PathBuf::from(p),
            Err(_) => PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("cuda").join("psb_gpu.dll"),
        }
    }

    pub fn load(path: Option<PathBuf>) -> Result<GpuLib, String> {
        let path = path.unwrap_or_else(GpuLib::default_path);
        if !path.exists() {
            return Err(fail(format!("{} not found (build it with cuda/build.sh); the CPU path is used", path.display())));
        }
        let wide: Vec<u16> = path.as_os_str().to_string_lossy().encode_utf16().chain(std::iter::once(0)).collect();
        let module = unsafe { LoadLibraryW(wide.as_ptr()) };
        if module.is_null() {
            return Err(fail(format!("LoadLibraryW({}) failed; the CPU path is used", path.display())));
        }
        let sym = |name: &str| -> Result<*mut c_void, String> {
            let c: Vec<u8> = name.bytes().chain(std::iter::once(0)).collect();
            let f = unsafe { GetProcAddress(module, c.as_ptr()) };
            if f.is_null() {
                Err(fail(format!("{} has no export {}", path.display(), name)))
            } else {
                Ok(f)
            }
        };
        let loaded = (|| -> Result<(FnDevice, FnCreate, FnOption, FnRun, FnFree, FnSpectrum), String> {
            unsafe {
                Ok((
                    std::mem::transmute::<*mut c_void, FnDevice>(sym("psb_gpu_device")?),
                    std::mem::transmute::<*mut c_void, FnCreate>(sym("psb_gpu_create")?),
                    std::mem::transmute::<*mut c_void, FnOption>(sym("psb_gpu_option")?),
                    std::mem::transmute::<*mut c_void, FnRun>(sym("psb_gpu_run")?),
                    std::mem::transmute::<*mut c_void, FnFree>(sym("psb_gpu_free")?),
                    std::mem::transmute::<*mut c_void, FnSpectrum>(sym("psb_gpu_spectrum")?),
                ))
            }
        })();
        let (device, create, option, run, free, spectrum) = match loaded {
            Ok(f) => f,
            Err(e) => {
                unsafe { FreeLibrary(module) };
                return Err(e);
            }
        };
        let mut name = vec![0u8; 256];
        if unsafe { device(name.as_mut_ptr(), name.len() as i32) } != 0 {
            unsafe { FreeLibrary(module) };
            return Err(fail(format!("no usable CUDA device ({}); the CPU path is used", cstr_buf(&name))));
        }
        Ok(GpuLib { module, create, option, run, free, spectrum, device: cstr_buf(&name), path })
    }

    pub fn context(&self, prob: &Problem) -> Result<GpuCtx<'_>, String> {
        let t = Instant::now();
        let m = &prob.m32;
        let tables = PsbTables {
            n: prob.n as i32,
            p: prob.p as i32,
            ld: m.ld as i32,
            nnz: m.o_idx.len() as i32,
            ltau: m.ltau.as_ptr(),
            ltau_t: m.ltau_t.as_ptr(),
            o_off: m.o_off.as_ptr(),
            o_idx: m.o_idx.as_ptr(),
            o_val: m.o_val.as_ptr(),
            wlin: m.wlin.as_ptr(),
            ya: m.ya.as_ptr(),
            ltau_out: m.ltau_out.as_ptr(),
            a2: m.a2,
            rr: m.rr,
        };
        let mut err = vec![0u8; 512];
        let ctx = unsafe { (self.create)(&tables, err.as_mut_ptr(), err.len() as i32) };
        if ctx.is_null() {
            return Err(fail(format!("context creation failed: {}", cstr_buf(&err))));
        }
        Ok(GpuCtx { lib: self, ctx, tc: std::cell::Cell::new(false), nspins: prob.nspins, upload_secs: t.elapsed().as_secs_f64() })
    }
}

impl Drop for GpuLib {
    fn drop(&mut self) {
        unsafe { FreeLibrary(self.module) };
    }
}

impl GpuCtx<'_> {
    pub fn set_option(&self, name: &str, value: i32) -> Result<(), String> {
        let c: Vec<u8> = name.bytes().chain(std::iter::once(0)).collect();
        if unsafe { (self.lib.option)(self.ctx, c.as_ptr(), value) } != 0 {
            return Err(fail(format!("unknown option {}", name)));
        }
        if name == "tc" {
            self.tc.set(value != 0);
        }
        Ok(())
    }

    pub fn run(&self, xs: &[f32], ys: &[f32], replicas: usize, opts: &DynOpts) -> Result<GpuRun, String> {
        let ns = self.nspins;
        if xs.len() != replicas * ns || ys.len() != replicas * ns {
            return Err(fail(format!("run: initial states have {} / {} entries, expected {}", xs.len(), ys.len(), replicas * ns)));
        }
        if self.tc.get() && !opts.discrete {
            eprintln!("[psb_solver] ERROR gpu: tensor-core products need the discrete mode (b in 0/1); this continuous run uses the f32 SIMT products");
        }
        let a0 = 1.0f32;
        let steps = opts.steps;
        let a_sched: Vec<f32> = (0..steps).map(|step| opts.a_start + (a0 - opts.a_start) * step as f32 / steps as f32).collect();
        let mut x = vec![0f32; replicas * ns];
        let mut active = vec![0u32; replicas * steps.max(1)];
        let mut timing = [0f64; 10];
        let mut err = vec![0u8; 512];
        let rc = unsafe {
            (self.lib.run)(
                self.ctx,
                replicas as i32,
                steps as i32,
                opts.c0,
                opts.dt,
                a_sched.as_ptr(),
                opts.discrete as i32,
                xs.as_ptr(),
                ys.as_ptr(),
                x.as_mut_ptr(),
                active.as_mut_ptr(),
                timing.as_mut_ptr(),
                err.as_mut_ptr(),
                err.len() as i32,
            )
        };
        if rc != 0 {
            return Err(fail(format!("run failed: {}", cstr_buf(&err))));
        }
        active.truncate(replicas * steps);
        Ok(GpuRun {
            x,
            active,
            total_secs: timing[0],
            upload_secs: timing[1],
            kernel_secs: timing[2],
            readback_secs: timing[3],
            gemm_variant: timing[4] as i32,
            skipped: timing[5],
            profile: [timing[6], timing[7], timing[8], timing[9]],
        })
    }

    pub fn batch(&self, opts: &DynOpts, key: &str, seed: u64, replicas: usize) -> Result<GpuRun, String> {
        let (xs, ys) = batch_initial(self.nspins, key, seed, replicas);
        self.run(&xs, &ys, replicas, opts)
    }
}

impl GpuCtx<'_> {
    pub fn spectrum(&self, shift: f64, iters: usize, early_tol: Option<f64>) -> Result<(Spectrum, f64), String> {
        let mut lam = [0f64; 2];
        let mut its = [0i32; 2];
        let mut secs = 0f64;
        let mut err = vec![0u8; 512];
        let rc = unsafe {
            (self.lib.spectrum)(self.ctx, iters as i32, early_tol.unwrap_or(0.0), shift, lam.as_mut_ptr(), its.as_mut_ptr(), &mut secs, err.as_mut_ptr(), err.len() as i32)
        };
        if rc != 0 {
            return Err(fail(format!("spectrum failed: {}", cstr_buf(&err))));
        }
        Ok((Spectrum { max: Eig { lam: lam[0], iters: its[0] as usize }, min: Eig { lam: lam[1], iters: its[1] as usize }, shift, macs: 0 }, secs))
    }
}

pub fn setup_gpu(prob: &Problem, exec: &Exec, gpu: &GpuCtx, opts: &SetupOpts) -> Result<Setup, String> {
    let t = Instant::now();
    let (c0_dense, ss) = prob.c0_dense(exec);
    let shift = prob.j_row_abs_max();
    let c0_secs = t.elapsed().as_secs_f64();
    let (spec, secs) = gpu.spectrum(shift, opts.iters, opts.early_tol)?;
    finish(c0_dense, ss, spec, opts, c0_secs, secs)
}

impl Drop for GpuCtx<'_> {
    fn drop(&mut self) {
        unsafe { (self.lib.free)(self.ctx) };
    }
}

pub fn batch_or_cpu(prob: &Problem, exec: &Exec, gpu: Option<&GpuCtx>, opts: &DynOpts, key: &str, seed: u64, replicas: usize) -> (Vec<f32>, bool) {
    match gpu {
        Some(g) => match g.batch(opts, key, seed, replicas) {
            Ok(run) => return (run.x, true),
            Err(e) => eprintln!("[psb_solver] ERROR gpu batch failed ({}); running the {} replicas on the CPU", e, replicas),
        },
        None => eprintln!("[psb_solver] ERROR no GPU context; running the {} replicas on the CPU", replicas),
    }
    let outs = bifurcate_batch(prob, exec, opts, key, seed, replicas);
    let mut x = Vec::with_capacity(replicas * prob.nspins);
    for o in outs {
        x.extend_from_slice(&o.x);
    }
    (x, false)
}
