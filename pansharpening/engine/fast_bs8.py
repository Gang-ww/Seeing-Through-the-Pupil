import torch

class FastBackward:
    def __init__(self, model, bs):
        self.model, self.bs, self.graph = model, bs, None

    def backward(self, *xs):
        self.model.zero_grad(set_to_none=True)
        loss = torch.nn.functional.l1_loss(self.model(*xs[1:]), xs[0])
        loss.backward()
        return loss.detach()

    def __call__(self, *xs):
        if len(xs[0]) != self.bs:
            return self.backward(*xs)
        if self.graph is None:
            self.inputs = tuple(x.clone() for x in xs)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                buffers = [(b,b.clone()) for b in self.model.buffers()]
                state = torch.cuda.get_rng_state()
                for _ in range(3):
                    self.backward(*self.inputs)
                for b, saved in buffers:
                    b.copy_(saved)
                torch.cuda.set_rng_state(state)
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.loss = self.backward(*self.inputs)
            self.grads = [(p,p.grad) for p in self.model.parameters()]
        else:
            for dst, src in zip(self.inputs,xs):
                dst.copy_(src)
            for p, grad in self.grads:
                p.grad = grad
        self.graph.replay()
        return self.loss

class CachedBatches:
    def __init__(self, dataset, generator, device, bs):
        self.data = [x.float().to(device) for x in (dataset.gt,dataset.lms,dataset.pan)]
        self.loader = torch.utils.data.DataLoader(range(len(dataset)),batch_size=bs,
            shuffle=True,generator=generator,num_workers=0)
    def __len__(self):
        return len(self.loader)
    def __iter__(self):
        for idx in self.loader:
            indices = idx.to(self.data[0].device)
            gt,lms,pan = (v.index_select(0,indices) for v in self.data)
            yield gt,None,lms,pan
