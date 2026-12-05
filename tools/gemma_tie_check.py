# SPDX-License-Identifier: Apache-2.0
# Check that a Gemma 4 QAT checkpoint's lm_head pair is byte identical to its embed_tokens pair, and
# print the SHA-256 of the 256 KiB sample the engine's tie guard hashes (src/safetensors.ts
# VERIFIED_TIES). A checkpoint whose sample digest is not in that table loads both pairs.
#
#   python3 tools/gemma_tie_check.py path/to/model.safetensors [...]
import hashlib, json, struct, sys

def main():
    out = []
    for f in sys.argv[1:]:
        with open(f, 'rb') as fh:
            n = struct.unpack('<Q', fh.read(8))[0]
            header = json.loads(fh.read(n))
            base = 8 + n
            def tensor(name):
                s, t = header[name]['data_offsets']
                fh.seek(base + s)
                return fh.read(t - s)
            codes = tensor('model.language_model.embed_tokens.embedding_quantized')
            scales = tensor('model.language_model.embed_tokens.embedding_scale')
            out.append({
                'file': f,
                'codesIdentical': codes == tensor('lm_head.weight'),
                'scalesIdentical': scales == tensor('lm_head.weight_scale'),
                'codesBytes': len(codes),
                'scaleBytes': len(scales),
                'codesSha256': hashlib.sha256(codes).hexdigest(),
                'scalesSha256': hashlib.sha256(scales).hexdigest(),
                'guardSampleSha256': hashlib.sha256(codes[:262144]).hexdigest(),
            })
    print(json.dumps(out, indent=1))

if __name__ == '__main__':
    main()
