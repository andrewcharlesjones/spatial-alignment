import pytest
import torch

from gpsa.models.vgpsa import VariationalGPSA, device


def make_model(modalities=("rna",), **kwargs):
    data = {
        mod: {
            "spatial_coords": torch.zeros(3, 2, device=device),
            "outputs": torch.zeros(3, 1, device=device),
            "n_samples_list": [1, 1, 1],
        }
        for mod in modalities
    }
    model = VariationalGPSA(
        data,
        m_X_per_view=1,
        m_G=1,
        data_init=False,
        n_latent_gps={mod: None for mod in data},
        **kwargs,
    ).to(device)
    return model, data


def run_model(model, data):
    coords = {mod: values["spatial_coords"] for mod, values in data.items()}
    return model(coords, model.view_idx, model.Ns)


def test_warp_sampling_uses_per_view_standard_deviations(monkeypatch):
    model, data = make_model()
    # At the single inducing point, with no jitter, the marginal variances
    # are exactly the squares of the six covariance factors.
    model.diagonal_offset = 0.0
    with torch.no_grad():
        model.Xtilde.zero_()
        model.delta_G_list.zero_()
        model.Omega_sqt_G_list[:, 0, 0] = torch.arange(1.0, 7.0, device=device)
        model.Omega_sqt_F_dict["rna"].fill_(1.0)

    # Take a deterministic draw one standard deviation above the mean.
    monkeypatch.setattr(
        torch.distributions.Normal, "rsample", lambda d: d.loc + d.scale
    )
    _, samples, _, _ = run_model(model, data)
    expected = torch.tensor([[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]], device=device)
    assert torch.allclose(samples["rna"][0], expected)


@pytest.mark.parametrize("variance", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_warp_variance(monkeypatch, variance):
    model, data = make_model()
    compute_moments = model.compute_mean_and_var

    def invalid_moments(*args):
        mean, var = compute_moments(*args)
        if var.ndim == 2:
            var[0, 0] = variance
        return mean, var

    monkeypatch.setattr(model, "compute_mean_and_var", invalid_moments)
    with pytest.raises(ValueError, match="warp marginal variances"):
        run_model(model, data)


def test_noise_parameter_count():
    default, _ = make_model()
    single, _ = make_model(n_noise_variance_params=1)
    assert default.noise_variance.shape == (2,)
    assert single.noise_variance.shape == (1,)


def test_three_modalities_can_use_three_noise_parameters():
    model, data = make_model(("rna", "protein", "image"), n_noise_variance_params=3)
    _, _, _, observed = run_model(model, data)
    loss = model.loss_fn(data, observed)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.noise_variance.grad.shape == (3,)
    assert torch.isfinite(model.noise_variance.grad).all()


def test_too_few_noise_parameters_for_likelihood():
    model, data = make_model(("rna", "protein"), n_noise_variance_params=1)
    _, _, _, observed = run_model(model, data)
    with pytest.raises(ValueError, match="one noise parameter per modality"):
        model.loss_fn(data, observed)
