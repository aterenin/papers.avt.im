+++
title = "Thompson Sampling using Prior-fitted Diffusion Transformers"
[extra]
authors = [
    {name = "Sihwa Park", url = "https://sihwa.ai", star = true},
    {name = "Jingsen Zhu", url = "https://jingsenzhu.github.io/", star = true},
    {name = "Vinamr Jain", url = "https://vinamr.dev"},
    {name = "Sheng-Yen Chou", url = "https://frankccccc.github.io/"},
    {name = "Alexander Terenin", url = "https://avt.im/"},
]
star = "Equal contribution"
venue = {name = "NeurIPS", date = 2026-12-06, url = "https://neurips.cc/Conferences/2026"}
buttons = [
    {name = "Paper", url = "https://arxiv.org/abs/2611.14656"},
    {name = "PDF", url = "https://arxiv.org/pdf/2611.14656"},
    {name = "Code", url = "https://github.com/sihwa-park/PFN-Thompson-Sampling"},
]
katex = true
large_card = false
favicon = false
+++

**TLDR**: We show that diffusion transformers can do in-context Thompson sampling at inference time, after a pre-training phase mirroring that of prior-fitted networks.
This enables one to perform Bayesian optimization using non-Gaussian-process priors: our results show that diffusion transformers using such priors can match and in some cases outperform traditional Gaussian process pipelines.

---

We study global optimization problems where we want to optimize an unknown function `$f : X\to\R$` in a sample-efficient setting.
We assume every evaluation is expensive, so we must balance exploring uncertain regions with exploiting promising observations---this is the explore-exploit tradeoff.
Bayesian optimization is a classical and state-of-the-art approach to this problem,[^bayesopt-book][^bdma-book] but models are generally restricted to Gaussian process priors.

More recently, prior-fitted networks have shown that transformers can approximate the posterior predictive distribution `$p(y \mid D, x)$`, suggesting a meta-learning scheme for optimization.[^pfn][^pfns4bo][^tabpfn]
Prior-fitted networks support flexible priors while shifting the training burden from the inference stage to the pre-training stage, but generally need output discretization to represent predictive distributions and require one to optimize an acquisition function after quantifying uncertainty.
Meanwhile, with the huge success of diffusion models in computer vision, there has been more work using expressive generative models for black-box optimization.
However, much of this work comes with bespoke training loss functions or regularizers to handle the exploration-exploitation tradeoff.[^ddom][^dibo][^diff-bbo]

# Bayesian optimization via Thompson sampling

To find the global optimum of `$f$`, _Thompson sampling_[^ts] is a natural Bayesian approach which involves building a posterior distribution `$f \mid x_{1:t},y_{1;t}$` for the unknown function, and then using the distribution's uncertainty to select the next data point `$x_{t+1}$`.
This is done by letting 
```
$$
x_{t+1} = \argmax_{x\in X} (f\mid x_{1:t},y_{1:t})(x)
$$
```
where `$f\mid x_{1:t},y_{1:t}$` is a random function distributed according to the posterior---thus, `$x_{t+1}$` is a randomized decision rule.
Thompson sampling often performs well in practice, but is historically restricted to Gaussian process models, because computing random function samples `$f\mid x_{1:t},y_{1:t}$` is not otherwise tractable.
It also requires numerical optimization, usually via multi-start gradient descent, to find the respective maximizer.

# Prior-fitted Diffusion Transformers

There has been significant recent interest in using diffusion models to perform black-box optimization, with the broader aim of understanding how to train foundation models for this task.
Approaches vary, with most focusing on integrating ideas from classifier-free guidance into this problem setting.

In this work, we study how to apply prior-fitted networks to perform Thompson sampling.
A _prior-fitted network_ is a foundation model, usually a transformer, that learns to perform Bayes' Rule to compute `$f(x_*) \mid x_{1:t},y_{1:t}$`.
Specifically, at inference time, we feed in the data `$x_{1:t},y_{1:t}$` and a test point `$x_*$` and the network returns a (tokenized) probability distribution over `$y_*$`.
Our aim will be to integrate this perspective into diffusion-based black-box optimization.

To do so, we introduce a framework doing in-context Thompson sampling using pre-trained diffusion transformers[^dit] while keeping the pipeline simple and rooted in decision-theoretic principles.
For this, like in prior-fitted networks, we first sample objective functions `$f$` from our prior to build a synthetic dataset of input-output pairs to feed into the diffusion transformer at pre-training time.
In our setting, however, we never introduce explicit test points `$x_*$`, and instead directly learn the Thompson sampling maximizer `$x_{t+1}$`---usually, by designing priors for which this is easy to obtain.
For example, most of our priors sample the maximizer uniformly at random, and then construct the rest of the random function `$f$` around this maximizer.
We then use the standard flow-matching loss[^flow-matching] to perform distribution-matching using the diffusion transformer.
Thus, our diffusion transformer learns to approximate the conditional distribution over maximizers, with respect to the distribution seen during training under the given prior.,
At inference time, this diffusion transformer performs Thompson sampling in context.
We illustrate the pipeline in Figure 1.



{% <figure alt={["PFN-Thompson-sampling"]} src={["overview.svg"]} dark_invert={[true]}> %}
**Figure 1.** A visual illustration of our computational pipeline.
{% </figure> %}

An advantage of this framework is its simplicity---it does not involve any specialized losses, regularizers, or multiple models interacting in a non-trivial way.
Instead, it directly learns the target distribution through a diffusion transformer.
This gives a clean way to do Thompson sampling according to Bayesian principles, while  allowing for substantial flexibility in the choice of priors.

# Non-Gaussian Priors

An advantage of our framework is its ability to handle general, and in particular non-Gaussian, priors.
This allows us to design priors with characteristics that Gaussian processes cannot capture such as priors over unimodal functions.

We propose a general non-Gaussian prior class for black-box optimization, called the _envelope-plus-wiggles prior_.
We construct this prior by:
1. Sampling the maximizer `$x^*$` uniformly at random within the domain.
2. Randomly sampling the shape of the function around the maximum.
3. Randomly sampling a noise distribution to add the above, which allows for multimodal functions.

This construction mirrors that of many global optimization benchmarks, which have a single global optimum surrounded by many local optima.
Concretely, this results the family
```
$$
f(x) = E(x; x^*) + g(x)\, W(x),
$$
```
where `$x^*$` is from step 1, `$E$` and `$W$` are from steps 2 and 3, and `$g$` is a sigmoid function that ensures the true optimum stays at `$x^*$` with high probability.
For `$E$`, we propose
```
$$
E(x; x^*) = \alpha - \Vert n(x) - n(x^*) \Vert^2,
$$
```
where `$\alpha$` is a randomly-sampled optimum height and `$n$` is a function that warps space, for instance by taking it to be a normalizing flow with random (non-learned) weights.[^real-nvp]
Here, note that since `$n$` is bijective, the function `$E$` is unimodal.
By setting `$W = 0$`, we therefore obtain a construction for general unimodal priors, in particular.
Figure 2 illustrates some samples from two different variations of this prior.

{% <figure alt={['Prior-examples']} src={["prior_samples.svg"]} dark_invert={[true]}> %}
**Figure 2.** A few sampled functions from two variations of the proposed prior class in two dimensions.
{% </figure> %}

For `$W$`, we generally use Gaussian processes via random Fourier features,[^rffs] including with a fixed length scale and with different randomly sampled length scales for different frequencies.

# Experiments

We evaluate our method on both synthetic and empirical benchmarks against diffusion-based and Gaussian-process-based baselines, as shown in Figure 3 and Figure 4 below.
Our approach is denoted as _PFN_ with different priors in parentheses, where _EWP-GP_ and _EWP-U_ represent the two different choices of `$W$`.

{% <figure alt={["Synthetic"]} src={["synthetic.svg"]} dark_invert={[true]}> %}
**Figure 3.** Comparison of performance on synthetic benchmarks under various priors.
{% </figure> %}

{% <figure alt={["Empirical"]} src={["empirical.svg"]} dark_invert={[true]}> %}
**Figure 4.** Comparison of performance on empirical benchmarks under various priors.
{% </figure> %}

From these results, we see that at least one of our priors generally matches or outperforms performance both kinds of baselines in most cases.
We also see that, in different problems, the strongest baseline tends to differ.
For our approach, we find that the best-performing prior varies across input dimensions and specific choice of benchmark.
Intuitively, this might occur because the right exploration-exploitation trade-off for the problem at hand might depend on its optimization landscape and time horizon, and training with different priors can provide the model with more options to handle these better.

# Conclusion

In this work, we develop a framework that performs Thompson sampling in-context with diffusion transformers.
Our results show that our method performs competitively on standard benchmarks when trained with the proposed class of priors.
Our work provides a way to construct and pre-train foundation models for black-box optimization which is rooted in Bayesian decision-theoretic principles.

# Citation

```bibtex
@inproceedings{park2026thompson,
  title={Thompson Sampling using Prior-fitted Diffusion Transformers},
  author={Park, Sihwa and Zhu, Jingsen and Jain, Vinamr and Chou, Sheng-Yen and Terenin, Alexander},
  booktitle={Advances in Neural Information Processing Systems},
  year={2026}
}
```

# References

[^bayesopt-book]: R. Garnett. Bayesian Optimization. Cambridge University Press, 2023.
[^bdma-book]: A. Terenin. Bayesian Decision-making Algorithms, 2026.
[^ddom]: S. Krishnamoorthy, S. M. Mashkaria, and A. Grover. Diffusion Models for Black-Box Optimization. ICML, 2023.
[^dibo]: T. Yun, K. Om, J. Lee, S. Yun, and J. Park. Posterior Inference with Diffusion Models for High-Dimensional Black-Box Optimization. ICML, 2025
[^diff-bbo]: D. Wu, N. L. Kuang, R. Niu, Y.-A. Wang, and R. Yu. Diff-BBO: Diffusion-Based Inverse Modeling for Black-Box Optimization. NeurIPS BDU Workshop, 2024.
[^ts]: W. R. Thompson. On the Likelihood That One Unknown Probability Exceeds Another in View of the Evidence of Two Samples. Biometrika, 1933.
[^pfn]: S. Müller, N. Hollmann, S. Pineda Arango, J. Grabocka, and F. Hutter. Transformers Can Do Bayesian Inference. ICLR, 2022.
[^pfns4bo]: S. Müller, M. Feurer, N. Hollmann, and F. Hutter. PFNs4BO: In-Context Learning for Bayesian Optimization. ICML, 2023.
[^tabpfn]: N. Hollmann, S. Müller, K. Eggensperger, and F. Hutter. TabPFN: A Transformer That Solves Small Tabular Classification Problems in a Second. ICLR, 2023.
[^dit]: W. Peebles and S. Xie. Scalable Diffusion Models with Transformers. ICCV, 2023.
[^flow-matching]: Y. Lipman, R. T. Q. Chen, H. Ben-Hamu, M. Nickel, and M. Le. Flow Matching for Generative Modeling. ICLR, 2023.
[^rffs]: A. Rahimi and B. Recht. Random Features for Large-Scale Kernel Machines. NeurIPS, 2007.
[^real-nvp]: L. Dinh, J. Sohl-Dickstein, and S. Bengio. Density Estimation Using Real NVP. ICLR, 2017.

