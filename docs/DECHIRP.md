# Letting radiod remove the sweep

> **Audience:** operators who choose a channel's mode, and developers
> **Status:** running on AC0G-B4's 4.4505 MHz channel since 2026-12-21
> **Verified against:** AC0G-B4 (dechirped) against AC0G-SIGMA (raw, same site), 2026-12-23, with `chirp-recorder agree`
> **Canonical for:** how a channel with `dechirp = true` works, and what it cannot hear

## What it does

A chirp sounder's signal slides through 25 kHz every second.  To record it raw, radiod sends the
whole 25 kHz, and chirp-recorder unwinds the slide in software.

radiod can do the unwinding instead.  It moves its own oscillator along with the sweep.  An echo
that left the transmitter at the same moment then comes out at a fixed frequency.  An echo that
travelled longer lags the oscillator, and comes out as another steady tone, 25.7 Hz higher for
each millisecond of delay.  **Delay has become pitch.**  One Fourier transform per sweep reads
every delay at once.

The delays we want span about 140 ms.  Those tones fit in 3.6 kHz, so radiod sends 8,000 samples
a second where the raw channel takes 128,000.

| For the 4.4505 MHz channel, 30 s interval | raw, 128 kS/s | dechirped, 8 kS/s |
|---|---|---|
| network | 1.02 MB/s | 0.064 MB/s |
| detector CPU (devbox, synthetic signal, five echoes) | 6.5 s | 0.76 s |

## How to turn it on

In the instance file, in a `[[channel]]` block, remove `sample_rate_hz` and add:

```toml
dechirp = true
delay_window_ms = [-30, 110]
```

Raw IQ stays the default.

## What it cannot do

- **It hears one window of delays.**  radiod filters away an echo outside `delay_window_ms`, and
  no row says so.  Choose the window from raw rows of the same channel.  Of 56,752
  raw rows from AC0G-B4 and AC0G-SIGMA at 4.4505 MHz, 2026-12-13 to 16, 121 fell outside -30 to
  110 ms, 111 of them on AC0G-B4 on one day.
- **It holds one group of transmitters per channel**: one centre, one sweep rate, one period.
- **An echo just outside the window can leave a false one inside.**  The transmitter's gate gives
  every echo a ladder of weaker copies about 20 ms apart.  The raw path sees the parent and
  discards the copies.  Here the filter may remove the parent and pass a copy.
- **It keeps no raw IQ**, so the physics stopgap cannot run on it.
- A fast sweep needs a narrow window.  At 26.25 MHz each millisecond takes 400 Hz: a 40 ms window
  needs 48,000 samples a second.

## How it compares with a raw channel

On 2026-12-23 AC0G-B4 dechirped 4.4505 MHz while AC0G-SIGMA, at the same site, recorded the
same channel raw.  `chirp-recorder agree` judged the day in two halves:

| | first half | second half |
|---|---|---|
| verdict | pass | pass |
| arrivals found again one interval later (the lower of the two receivers) | 72 % | 72 % |
| median offset, B4 to SIGMA | 0.05 µs | 0.43 µs |
| intervals where every arrival shifted together | 0 | 0 |

B4 reported 20,503 arrivals that day, SIGMA 15,827.

One trap, now handled.  An arrival row carries the UTC second its echo arrived in.  A raw
interval opens on a second, so all its arrivals carry that second.  A dechirped interval opens
part way into one (2.04 s on B4), so its later echoes carry the next second.  `agree` once
grouped arrivals by that second, saw each dechirped interval as two, and failed B4 for not
repeating itself.  It now places each arrival in its capture interval.  Anything else that
groups arrival rows by second must do the same.

## How a delay gets its time

radiod's sweep runs on its A/D sample count.  Three steps tie it to UTC.

1. **Command.**  chirp-recorder works out which count falls on the UTC second, from T6's anchor
   file, or from radiod's own GPS time where T6 does not run.  It commands the sweep to start at
   the middle of the delay window, so the tones sit evenly about zero.
2. **Read back.**  Every status reply says at which count the sweep really started.  The
   read-back places the echoes.  So an inexact command moves the window, and moves no delay.
3. **Label.**  The interval's own label gives UTC, as on the raw path, with the same wait for T6
   to confirm it.

radiod keeps two counts that differ: the A/D sample, and the count in its status pair.  With
20 ms blocks and radiod's filter at 129.6 MS/s they stand 17.5 ms apart.
`hamsci_dsp.counter_map.CounterMap.adc_offset` converts, and the source refuses a radiod whose
counters pair any other way.

## What ends an interval

An interval counts only if every status reply, from before its first sample to after its last,
showed the same sweep.  Otherwise it is dropped (`sweep_dropped` in the source's counters).
After a radiod restart the channel is made again and swept again.  A radiod that ignores five
commands in a row stops the source, which tries afresh 30 seconds later.

T6 moves a running sweep only when it finds the start more than 2 ms off.

## What differs inside the detector

`core/dechirped.py` uses the raw detector's steps and thresholds.  Three losses come with the
method, and its templates carry them, so they cost a little signal and bias nothing:

- An echo that lags the oscillator by 50 ms overlaps it for only 950 ms of each second.
- radiod turns its sweep over at the next 20 ms block, not at the exact instant.  The detector
  drops the samples between.
- radiod's filter cuts off the gate's outer copies.

On synthetic signals the levels came out up to about 1 dB below the raw path's.

## Related

- [SWEEP-TIMING.md](SWEEP-TIMING.md): every delay counts from the sweep's onset.
- radiod's man page (ka9q-radio `docs/ka9q-radio-3.md`): `sweep-rate`, `sweep-start`, and the
  limits on adding sweeps in phase.
