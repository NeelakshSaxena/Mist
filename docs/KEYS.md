# Watermark keys: encrypted, rotatable, and bound to the picture

**Status: experimental, on branch `veil/key-hardening` (built on `veil/v2`). Not merged.**

## The weakness

Mist marks every photo with one secret key, written raw to `embed.key`. The same key
embeds and reads the mark. Anyone who copied that file could:

1. **forge**: stamp your image ID, with a valid keyed tag, onto any picture;
2. **strip**: find the mark exactly and remove it;
3. and there was no way to recover: no second key, no way to say "this key leaked".

`owner.key` (the Ed25519 key that signs registry records) was also stored raw.

## What changed

| | before | now |
|---|---|---|
| Key files | `embed.key`, `owner.key`, raw bytes | `embed.keyring`, `owner.key.enc`: scrypt (N=2^15, r=8, p=1) + AES-256-GCM, one passphrase (`MIST_PASSPHRASE` or prompt), mode 0600 |
| Keys per owner | one, forever | epochs: `keys rotate` starts a new one; old ones still read old photos |
| Leaked key | nothing to do | `keys revoke --epoch N`: marks read with that key stop counting as proof |
| Which key marked a photo | unknown | signed `wm_epoch` field in the registry record |
| A valid mark on the wrong picture | reported as verified | `verdict: mark_on_other_image` |

The readable part of `embed.keyring` (epochs, key ids, status) is authenticated together
with the encrypted keys, so editing it, for example to un-revoke an epoch, makes the file
fail to open. Key ids are a hash of the key and are safe to publish.

`verify` now returns one `verdict`:

| verdict | meaning |
|---|---|
| `verified` | mark verified, signed record valid, picture matches the registered one |
| `key_revoked` | as above, but the key that read the mark was revoked; the fingerprint match and signed record still stand, the mark does not |
| `mark_on_other_image` | valid mark, but the picture does not look like the registered one: copied or forged mark |
| `wrong_key_epoch` | mark read with a different epoch than the record names: forged with an old key |
| `bad_record` | record signature fails |
| `unknown_id` | mark verified, ID not in this registry |
| `similar_only` | looks like a registered image, no mark confirmed |

### The binding check

A mark only proves something about *this* picture if the picture still looks like the
one registered under the decoded ID. Mist already stores perceptual hashes of each
registered photo (full frame, crops, small rotations). Verification now compares the
query, in all 8 flips and 90-degree rotations, against them and needs a distance of at
most 64 of 256 bits, the same limit the fingerprint search uses.

Measured on 15 distinct photos from `skimage.data` (CPU, Dec 17, 2026):

| | pHash distance |
|---|---|
| protected photo after JPEG 75 / JPEG 30 / resize 50% / blur 2 / hflip | at most 6 / 8 / 4 / 2 / 0 |
| after crop 20% / rotate 2 degrees / brightness +30 | at most 14 / 24 / 44 |
| a different photo (210 pairs) | at least 88 |

So on this small set ordinary edits stay well inside the limit and unrelated photos are
well outside it. That is 15 photos, not a benchmark; ARENA should measure it at scale.

## Use

```
mist2 init --dir mistdata                 # encrypted by default; --unencrypted for the old files
mist2 keys encrypt --dir mistdata         # migrate an existing folder; old photos stay verifiable (epoch 0)
mist2 keys list --dir mistdata            # epochs, key ids, status (no secrets)
mist2 keys rotate --dir mistdata          # new active epoch
mist2 keys revoke --epoch 0 --reason "laptop stolen" --dir mistdata
```

`keys encrypt` reads the raw files back from the new encrypted ones before deleting them
(`--keep-plain` keeps them). Back up the new files and the passphrase: without the
passphrase the keys cannot be recovered.

## Costs (CPU, 512x512)

| | time |
|---|---|
| verify, 1 epoch (marked / unmarked photo) | 48 ms / 93 ms |
| verify, 3 epochs (mark under the oldest / unmarked) | 203 ms / 234 ms |
| open the keyring (scrypt) | about 0.2 s, once per command |

Each extra epoch is one more full detection pass, and the false-accept bound in the
output is multiplied by the number of epochs tried.

## What this does not fix

* **The watermark is still symmetric.** Whoever holds a key can read, forge and strip
  marks made with it. Encryption protects the key at rest; rotation and revocation limit
  a leak to one epoch's photos. They do not make a leaked key harmless.
* **No keyless public verification of the mark.** Publishing a detection key would let
  anyone strip marks. Public, keyless checking is what the signed VEIL manifest
  (`mist2 manifest`, `verify-manifest`) is for.
* **The binding check stops a mark moved onto a different picture, not onto an edited
  copy of the same picture.** Someone with a stolen key can still stamp your ID on a
  doctored version of your own photo, as long as it stays perceptually close. Rotate and
  revoke after a leak.
* **Key epochs are not yet in the signed key log.** Rotation and revocation are recorded
  in the encrypted keyring only. Signing these events into the VEIL key log, so others
  can see when an epoch was revoked, is the next step.
* **Lineage stamps** use keys derived per epoch the same way, but `lineage.trace` does
  not apply the binding check yet.
* One passphrase protects all key files. A hardware key or OS keychain is not wired in.
