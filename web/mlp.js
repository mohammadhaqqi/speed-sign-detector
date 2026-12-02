// Runs the OpenCV ANN_MLP stored in 40.xml (node "DigitOCR") without OpenCV.
// Mirrors cv::ml::ANN_MLP::predict for the SIGMOID_SYM activation:
//   input  -> x * input_scale[2i] + input_scale[2i+1]
//   layer  -> f(sum_i a_i * W[i][j] + W[bias][j]),  f(z) = beta * (1 - e^(-alpha z)) / (1 + e^(-alpha z))
//   output -> y * output_scale[2j] + output_scale[2j+1]

function numbers(el) {
  return Float64Array.from(el.textContent.trim().split(/\s+/), Number);
}

function child(root, name) {
  const el = root.getElementsByTagName(name)[0];
  if (!el) throw new Error(`40.xml: missing <${name}>`);
  return el;
}

export class MLP {
  constructor({ layerSizes, alpha, beta, inputScale, outputScale, weights }) {
    Object.assign(this, { layerSizes, alpha, beta, inputScale, outputScale, weights });
  }

  static parse(xmlText) {
    const doc = new DOMParser().parseFromString(xmlText, 'application/xml');
    const root = doc.getElementsByTagName('DigitOCR')[0];
    if (!root) throw new Error('40.xml: missing <DigitOCR>');

    const activation = child(root, 'activation_function').textContent.trim();
    if (activation !== 'SIGMOID_SYM') throw new Error(`Unsupported activation ${activation}`);

    const layerSizes = Array.from(numbers(child(child(root, 'layer_sizes'), 'data')));
    const weightsEl = child(root, 'weights');
    const weights = Array.from(weightsEl.children, numbers);

    // Sanity-check shapes: each layer is (n_in + 1) x n_out, bias in the last row.
    weights.forEach((w, l) => {
      const expected = (layerSizes[l] + 1) * layerSizes[l + 1];
      if (w.length !== expected) throw new Error(`Layer ${l}: ${w.length} weights, expected ${expected}`);
    });

    return new MLP({
      layerSizes,
      alpha: Number(child(root, 'f_param1').textContent),
      beta: Number(child(root, 'f_param2').textContent),
      inputScale: numbers(child(root, 'input_scale')),
      outputScale: numbers(child(root, 'output_scale')),
      weights,
    });
  }

  predict(input) {
    const { inputScale, outputScale, weights, layerSizes, alpha, beta } = this;
    let a = new Float64Array(layerSizes[0]);
    for (let i = 0; i < a.length; i++) a[i] = input[i] * inputScale[2 * i] + inputScale[2 * i + 1];

    weights.forEach((W, l) => {
      const nIn = layerSizes[l], nOut = layerSizes[l + 1];
      const out = new Float64Array(nOut);
      for (let j = 0; j < nOut; j++) {
        let z = W[nIn * nOut + j];
        for (let i = 0; i < nIn; i++) if (a[i] !== 0) z += a[i] * W[i * nOut + j];
        const t = Math.exp(-alpha * z);
        out[j] = Number.isFinite(t) ? (beta * (1 - t)) / (1 + t) : -beta;
      }
      a = out;
    });

    return Array.from(a, (y, j) => y * outputScale[2 * j] + outputScale[2 * j + 1]);
  }
}
