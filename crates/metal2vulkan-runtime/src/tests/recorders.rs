//! The device's idle recorders (`crate::record`), on every device of the cfg's kind: a burst of
//! recorders past `IDLE_MAX`, each with a command buffer recorded and a hazard table, given back,
//! leaves `WARM` idle that kept their pools' memory and their tables, and the rest up to
//! `IDLE_MAX` idle with both released; the reaper destroys those past `IDLE_MAX`. Recorders taken
//! within the warm ones are taken from them and come back among them, and the released ones record
//! again.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::device::Core;
    use crate::hazard::Access;
    use crate::record::{self, Recorder, IDLE_MAX, WARM};
    use crate::tests::command::on_device::each_device;
    use crate::tests::labels::Label;

    /// A resource id each recorder marks, so its hazard table holds 4,096 marks.
    const ID: u32 = 4095;

    /// `count` recorders, each with a command buffer recorded and ended, and [`ID`] marked.
    fn recorded(core: &Core, count: usize) -> Vec<Recorder> {
        (0..count)
            .map(|_| {
                let mut recorder = core.recorders.take(&core.device).expect("a recorder");
                let buffer = recorder.next(&core.device).expect("a command buffer");
                recorder.hazards.mark(ID, Access::Write);
                record::end(&core.device, buffer, false, &[], None, &core.counters)
                    .expect("the command buffer ended");
                recorder
            })
            .collect()
    }

    fn give_back(core: &Core, recorders: Vec<Recorder>) {
        for recorder in recorders {
            core.recorders.give_back(core, recorder);
        }
    }

    /// A burst of [`IDLE_MAX`] and 8 recorders, given back: the first [`WARM`] kept their memory and
    /// tables, the rest up to `IDLE_MAX` released both. Taking the warm ones again leaves the
    /// released ones idle, and giving them back makes them warm again; taking every idle one
    /// records into the released ones too, and their give-back leaves the same split.
    #[test]
    fn a_burst_s_recorders_past_the_warm_ones_release_their_memory() {
        each_device(Label::RecordersBurst, |name, _, device| {
            let core = device.core();
            core.pool.await_internals();
            let cold = IDLE_MAX - WARM;
            give_back(core, recorded(core, IDLE_MAX + 8));
            assert_eq!(
                core.recorders.idle(),
                [(WARM, WARM), (cold, 0)],
                "{name}: the burst given back (kept, with tables; released, with tables)"
            );
            let warm = recorded(core, WARM);
            assert_eq!(
                core.recorders.idle(),
                [(0, 0), (cold, 0)],
                "{name}: the warm ones taken"
            );
            give_back(core, warm);
            assert_eq!(
                core.recorders.idle(),
                [(WARM, WARM), (cold, 0)],
                "{name}: the warm ones given back"
            );
            give_back(core, recorded(core, IDLE_MAX));
            assert_eq!(
                core.recorders.idle(),
                [(WARM, WARM), (cold, 0)],
                "{name}: every idle one taken and given back"
            );
            println!(
                "recorders burst: {name}: {} given back, {WARM} idle kept their memory, {cold} \
                 released it",
                IDLE_MAX + 8
            );
        });
    }
}
