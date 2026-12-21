
#include<cstdio>
#include<cstdlib>
#include<cmath>
#include <string>
#include <iostream>

#ifndef _GNUPLOT_HPP_
#define _GNUPLOT_HPP_

class GNUplot {
public:
    // persistent=true: ventana queda abierta al cerrar el pipe (no interactiva)
    // persistent=false: ventana interactiva, usar pause -1 para mantenerla
    GNUplot(bool persistent = true) {
        std::string cmd = persistent ? "gnuplot -persistent" : "gnuplot";
#ifdef WIN32
        gnuplotpipe = _popen(cmd.c_str(), "w");
#else
        gnuplotpipe = popen(cmd.c_str(), "w");
#endif
        if (!gnuplotpipe) {
            throw("Gnuplot not found !");
        }
    }

    ~GNUplot() {
        fflush(gnuplotpipe);
#ifdef WIN32
        _pclose(gnuplotpipe);
#else
        pclose(gnuplotpipe);
#endif
    }

    void operator()(const std::string& command) {
        fprintf(gnuplotpipe, "%s\n", command.c_str());
        fflush(gnuplotpipe);
    }

protected:
    FILE *gnuplotpipe;
};

#endif // _GNUPLOT_HPP_
