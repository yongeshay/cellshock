from engine.providers import Provider, provider


@provider("footage", "none", "No real footage", "Use AI images / clips or the drawn background instead.")
class NoFootage(Provider):
    is_footage = False
    def find(self, scenes, durs, folder, brain=None, log=print): return []
